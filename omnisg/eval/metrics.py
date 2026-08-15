"""评测指标实现（OmniSG-Design.md §8.1）。Web 与 CLI 共用同一实现。"""
from __future__ import annotations

from collections import defaultdict
from typing import Optional

from ..core.schema import SceneGraph
from .matcher import LabelMatcher

DEFAULT_KS = [20, 50, 100]

# 需要 grounding 对应约束的协议（对照经典 SGG 协议，见 eval 页指标说明）
IOU_MODES = {"sgdet", "sgcls", "predcls"}


# ---------------------------------------------------------------- helpers

def _triplets(graph: SceneGraph) -> list[dict]:
    """graph → 边条目（带节点 id 与 label），按 confidence 降序。"""
    label = {n.id: n.label for n in graph.nodes}
    trips = [
        {"sid": e.subject, "oid": e.object,
         "subject": label.get(e.subject, ""), "predicate": e.predicate,
         "object": label.get(e.object, ""), "confidence": e.confidence,
         "time_range": e.time_range}  # 视频：关系成立的时间区间
        for e in graph.edges
    ]
    trips.sort(key=lambda t: -t["confidence"])
    return trips


def _assign_one_to_one(n_pred: int, n_gt: int,
                       weights: dict[tuple[int, int], float]) -> list[tuple[int, int]]:
    """一对一指派：匈牙利算法求全局最优（scipy），不可用时退回贪心。

    weights 只含允许配对的 (i, j)；权重设计为 1 + iou，先最大化配对数、
    再最大化总 IoU（贪心会被"一个预测同时压住两个 GT"的构型错配：
    高 IoU 先占坑，另一个预测被挤成无配对）。
    """
    if not weights:
        return []
    try:
        import numpy as np
        from scipy.optimize import linear_sum_assignment

        cost = np.zeros((n_pred, n_gt))
        for (i, j), w in weights.items():
            cost[i, j] = -w
        rows, cols = linear_sum_assignment(cost)
        return [(int(i), int(j)) for i, j in zip(rows, cols) if (int(i), int(j)) in weights]
    except ImportError:  # scipy 未装：贪心兜底（结果可能次优）
        order = sorted(weights.items(), key=lambda kv: -kv[1])
        used_p: set = set()
        used_g: set = set()
        out = []
        for (i, j), _ in order:
            if i in used_p or j in used_g:
                continue
            used_p.add(i)
            used_g.add(j)
            out.append((i, j))
        return out


def correspond_nodes(pred: SceneGraph, gt: SceneGraph, matcher: LabelMatcher,
                     mode: str, iou_threshold: float = 0.5) -> dict[str, str]:
    """按 grounding IoU 建立 pred→gt 节点一对一对应（匈牙利最优指派）。

    sgdet 额外要求 label 匹配（检测协议里框和类别都得对才算同一实体）；
    sgcls/predcls 仅按 IoU（框视为给定，类别是否正确由各指标自行判定）。
    """
    weights: dict[tuple[int, int], float] = {}
    for i, p in enumerate(pred.nodes):
        for j, g in enumerate(gt.nodes):
            iou = _node_grounding_iou(p, g)
            if iou is None or iou < iou_threshold:
                continue
            if mode == "sgdet" and not (matcher.match(p.label, g.label)
                                        or matcher.match(p.raw_label, g.label)):
                continue
            weights[(i, j)] = 1.0 + iou  # 配对数优先，IoU 次之
    assign = _assign_one_to_one(len(pred.nodes), len(gt.nodes), weights)
    return {pred.nodes[i].id: gt.nodes[j].id for i, j in assign}


def _time_compatible(p: dict, g: dict) -> bool:
    """视频：pred/gt 均带 time_range 时要求时间区间相交（否则不同时段的
    同名关系会串——"chasing[0-1]" 不应命中 GT "chasing[6-9]"）。任一方
    无时间信息则不作时间约束（图像/文本不受影响）。"""
    a, b = p.get("time_range"), g.get("time_range")
    if not a or not b:
        return True
    return min(a[1], b[1]) - max(a[0], b[0]) > 0


def _triplet_hit(p: dict, g: dict, matcher: LabelMatcher, mode: str,
                 corr: Optional[dict]) -> bool:
    """一条预测三元组是否命中一条 GT 三元组（按协议）。"""
    if not _time_compatible(p, g):
        return False
    if mode == "phrase":  # label 级：三项标签匹配即可，无定位约束
        return (matcher.match(p["subject"], g["subject"])
                and matcher.match(p["predicate"], g["predicate"])
                and matcher.match(p["object"], g["object"]))
    # 定位约束协议：两端节点必须与 GT 节点对应
    if corr is None or corr.get(p["sid"]) != g["sid"] or corr.get(p["oid"]) != g["oid"]:
        return False
    if not matcher.match(p["predicate"], g["predicate"]):
        return False
    if mode == "predcls":  # 类别视为给定，只判谓词
        return True
    # sgcls / sgdet：两端类别也必须正确
    return (matcher.match(p["subject"], g["subject"])
            and matcher.match(p["object"], g["object"]))


def _box_iou(a: Optional[list], b: Optional[list]) -> Optional[float]:
    if not a or not b:
        return None
    ax0, ay0, ax1, ay1 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx0, by0, bx1, by1 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    ix = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    iy = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _mask_iou(rle_a: Optional[str], rle_b: Optional[str]) -> Optional[float]:
    if not rle_a or not rle_b:
        return None
    import numpy as np

    from ..vision.rle import decode_mask

    ma, mb = decode_mask(rle_a), decode_mask(rle_b)
    if ma.shape != mb.shape:
        return None
    inter = np.logical_and(ma, mb).sum()
    union = np.logical_or(ma, mb).sum()
    return float(inter / union) if union > 0 else 0.0


def _span_iou(spans_a: list, spans_b: list) -> float:
    """两组字符区间的并集 IoU。"""
    def to_set(spans):
        s = set()
        for sp in spans:
            s.update(range(sp["start"], sp["end"]))
        return s

    sa, sb = to_set(spans_a), to_set(spans_b)
    if not sa and not sb:
        return 1.0
    union = len(sa | sb)
    return len(sa & sb) / union if union else 0.0


def _time_iou(a: Optional[list], b: Optional[list]) -> Optional[float]:
    """两个 [t0, t1] 时间区间的 IoU。"""
    if not a or not b or len(a) != 2 or len(b) != 2:
        return None
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else None


def _track_range(g) -> Optional[list]:
    """track 的时间范围（优先 time_range，否则从帧区域推导）。"""
    if g.time_range:
        return g.time_range
    times = [r.time for r in g.track if r.time is not None]
    return [min(times), max(times)] if times else None


def _track_iou(gp, gg) -> Optional[float]:
    """视频 st-IoU = 时间区间 IoU × 帧配对空间 IoU 均值。

    空间部分：以较稀疏一侧的 track 为基准，逐区域找对侧最近帧
    （time 相差 ≤0.5s，无 time 字段则帧号相差 ≤5），mask IoU 优先、
    bbox IoU 兜底；配不上对侧的区域计 0。pred 是关键帧稀疏 track、
    gt 是逐帧稠密标注时也能公平对齐。
    """
    ta = [r for r in gp.track if r.bbox or r.mask_rle]
    tb = [r for r in gg.track if r.bbox or r.mask_rle]
    t_iou = _time_iou(_track_range(gp), _track_range(gg))
    if not ta or not tb:
        return t_iou  # 无帧区域：退化为纯时间 IoU
    if len(ta) > len(tb):
        ta, tb = tb, ta
    use_time = all(r.time is not None for r in ta + tb)

    def key(r):
        return r.time if use_time else r.frame

    tol = 0.5 if use_time else 5
    tb_sorted = sorted(tb, key=key)
    total = 0.0
    for r in ta:
        nearest = min(tb_sorted, key=lambda x: abs(key(x) - key(r)))
        if abs(key(nearest) - key(r)) > tol:
            continue  # 无对侧帧，计 0
        iou = _mask_iou(r.mask_rle, nearest.mask_rle)
        if iou is None:
            iou = _box_iou(r.bbox, nearest.bbox) or 0.0
        total += iou
    spatial = total / len(ta)
    return spatial * t_iou if t_iou is not None else spatial


def _clip_polygon(subject: list, clip: list) -> list:
    """Sutherland–Hodgman：凸多边形裁剪（顶点逆时针）。"""
    def inside(p, a, b):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0

    def intersect(p1, p2, a, b):
        dx1, dy1 = p2[0] - p1[0], p2[1] - p1[1]
        dx2, dy2 = b[0] - a[0], b[1] - a[1]
        denom = dx1 * dy2 - dy1 * dx2
        if abs(denom) < 1e-12:
            return p2
        t = ((a[0] - p1[0]) * dy2 - (a[1] - p1[1]) * dx2) / denom
        return (p1[0] + t * dx1, p1[1] + t * dy1)

    output = subject
    for i in range(len(clip)):
        a, b = clip[i], clip[(i + 1) % len(clip)]
        if not output:
            return []
        inp, output = output, []
        for j in range(len(inp)):
            cur, prev = inp[j], inp[j - 1]
            if inside(cur, a, b):
                if not inside(prev, a, b):
                    output.append(intersect(prev, cur, a, b))
                output.append(cur)
            elif inside(prev, a, b):
                output.append(intersect(prev, cur, a, b))
    return output


def _poly_area(poly: list) -> float:
    if len(poly) < 3:
        return 0.0
    s = 0.0
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2


def _obb_corners_2d(center, size, yaw: float) -> list:
    """竖直 OBB 的 xy 平面四角（逆时针）。"""
    import math

    hx, hy = size[0] / 2, size[1] / 2
    c, s = math.cos(yaw), math.sin(yaw)
    corners = []
    for dx, dy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)):
        corners.append((center[0] + dx * c - dy * s,
                        center[1] + dx * s + dy * c))
    return corners


def _obb3d_iou(a, b) -> Optional[float]:
    """竖直朝上（yaw-only）OBB 的 3D IoU：z 轴区间重叠 × 旋转矩形交面积。"""
    if a is None or b is None:
        return None
    za = (a.center[2] - a.size[2] / 2, a.center[2] + a.size[2] / 2)
    zb = (b.center[2] - b.size[2] / 2, b.center[2] + b.size[2] / 2)
    z_inter = max(0.0, min(za[1], zb[1]) - max(za[0], zb[0]))
    if z_inter <= 0:
        return 0.0
    yaw_a = (a.rotation or [0.0])[0]
    yaw_b = (b.rotation or [0.0])[0]
    poly = _clip_polygon(_obb_corners_2d(a.center, a.size, yaw_a),
                         _obb_corners_2d(b.center, b.size, yaw_b))
    inter = _poly_area(poly) * z_inter
    va = max(a.size[0] * a.size[1] * a.size[2], 1e-9)
    vb = max(b.size[0] * b.size[1] * b.size[2], 1e-9)
    union = va + vb - inter
    return inter / union if union > 0 else 0.0


def _node_grounding_iou(pred_node, gt_node) -> Optional[float]:
    gp, gg = pred_node.grounding, gt_node.grounding
    if gp is None or gg is None or gp.type != gg.type:
        return None
    if gp.type == "image_region":
        iou = _mask_iou(gp.mask_rle, gg.mask_rle)
        return iou if iou is not None else _box_iou(gp.bbox, gg.bbox)
    if gp.type == "text_span":
        return _span_iou([s.model_dump() for s in gp.spans],
                         [s.model_dump() for s in gg.spans])
    if gp.type == "video_track":
        return _track_iou(gp, gg)
    if gp.type == "pc_segment":
        return _obb3d_iou(gp.bbox3d, gg.bbox3d)
    return None


def match_nodes(pred: SceneGraph, gt: SceneGraph, matcher: LabelMatcher) -> list[tuple]:
    """label 匹配 + grounding IoU 的一对一节点配对（匈牙利最优指派）。

    返回 [(pred_node, gt_node, iou|None)]；无 grounding 的 label 配对同样
    计入（IoU 记 None），权重设计保证配对数优先、总 IoU 次之。
    """
    weights: dict[tuple[int, int], float] = {}
    ious: dict[tuple[int, int], Optional[float]] = {}
    for i, p in enumerate(pred.nodes):
        for j, g in enumerate(gt.nodes):
            if not (matcher.match(p.label, g.label)
                    or matcher.match(p.raw_label, g.label)
                    or matcher.match(p.label, g.raw_label)):
                continue
            iou = _node_grounding_iou(p, g)
            ious[(i, j)] = iou
            weights[(i, j)] = 1.0 + (iou if iou is not None else 0.0)
    assign = _assign_one_to_one(len(pred.nodes), len(gt.nodes), weights)
    return [(pred.nodes[i], gt.nodes[j], ious[(i, j)]) for i, j in assign]


# ---------------------------------------------------------------- metrics

def _pair_ok(p: dict, g: dict, matcher: LabelMatcher, mode: str,
             corr: Optional[dict]) -> bool:
    """预测三元组的 subject/object 对是否对应 GT 三元组的对（按协议）。"""
    if mode == "phrase":
        return (matcher.match(p["subject"], g["subject"])
                and matcher.match(p["object"], g["object"]))
    return (corr is not None
            and corr.get(p["sid"]) == g["sid"] and corr.get(p["oid"]) == g["oid"])


def triplet_scores(pred: SceneGraph, gt: SceneGraph, matcher: LabelMatcher,
                   mode: str, corr: Optional[dict],
                   ks: list[int] = DEFAULT_KS) -> dict:
    """单样本、单协议的四项三元组指标计数（比例在 evaluate 里聚合后计算）。

    - recall（R@K，graph constraint）：每个 (subject, object) 对只保留
      confidence 最高的一条谓词预测，排序取前 K，与 GT 一对一贪心匹配；
    - ng_recall（No Graph Constraint R@K）：不做 pair top-1 过滤，全部谓词
      候选进入前 K，GT 命中判定为成员关系（不消耗配额）；
    - topk_accuracy（A@K）：视 pair 为给定——先筛出"pair 与某 GT 对对应"的
      预测，在这个子集内取前 K，判 GT 谓词是否被命中（对照 SGB 的 A@K）；
    - per_predicate：graph-constraint 命中按 GT 谓词分组（供 mR@K 宏平均）。
    """
    ranked = _triplets(pred)
    gt_trips = _triplets(gt)

    # graph constraint：每个有序 pair 仅保留最高分谓词。
    # 视频扩展：同 pair 的多条谓词若时间区间互不相交（holding[2,5] 与
    # throwing[5,6] 是不同时段的不同状态），不构成冲突、均可保留；
    # 无时间信息的边维持经典 top-1 语义。
    accepted_ranges: dict = {}
    constrained = []
    for t in ranked:
        key = (t["sid"], t["oid"])
        prev = accepted_ranges.setdefault(key, [])
        conflict = any(_time_compatible(t, {"time_range": tr}) for tr in prev)
        if not conflict:
            prev.append(t.get("time_range"))
            constrained.append(t)
    # A@K 的候选：pair 与任一 GT 对对应的预测（pair 视为给定，重新排序）
    given_pair = [p for p in ranked
                  if any(_pair_ok(p, g, matcher, mode, corr) for g in gt_trips)]

    k_labels = [(str(k), k) for k in sorted(set(ks))] + [("all", len(ranked))]
    out = {"gt_total": len(gt_trips),
           "recall": {}, "ng_recall": {}, "topk_accuracy": {},
           "per_predicate": {}}
    for klabel, k in k_labels:
        # R@K：graph constraint + 一对一
        topc = constrained[:k] if k else []
        used: set = set()
        pp = defaultdict(lambda: [0, 0])
        hits = 0
        for g in gt_trips:
            hit = False
            for i, p in enumerate(topc):
                if i in used:
                    continue
                if _triplet_hit(p, g, matcher, mode, corr):
                    used.add(i)
                    hit = True
                    break
            hits += hit
            pp[g["predicate"]][0] += hit
            pp[g["predicate"]][1] += 1
        out["recall"][klabel] = hits
        out["per_predicate"][klabel] = {name: tuple(v) for name, v in pp.items()}
        # ng-R@K：无约束成员判定
        topn = ranked[:k] if k else []
        out["ng_recall"][klabel] = sum(
            any(_triplet_hit(p, g, matcher, mode, corr) for p in topn)
            for g in gt_trips)
        # A@K：给定 pair 的子集内前 K
        topa = given_pair[:k] if k else []
        out["topk_accuracy"][klabel] = sum(
            any(_pair_ok(p, g, matcher, mode, corr)
                and matcher.match(p["predicate"], g["predicate"]) for p in topa)
            for g in gt_trips)
    return out


def predicate_metrics(pred: SceneGraph, gt: SceneGraph, matcher: LabelMatcher,
                      mode: str = "phrase", corr: Optional[dict] = None) -> dict:
    """给定 subject/object 配对正确的前提下，谓词是否正确 + 混淆计数。
    phrase 模式按标签配对；定位协议按节点对应（corr）配对，消除同名实例混淆。"""
    pred_trips = _triplets(pred)
    gt_trips = _triplets(gt)

    def pair_ok(p, g):
        if mode == "phrase":
            return (matcher.match(p["subject"], g["subject"])
                    and matcher.match(p["object"], g["object"]))
        return (corr is not None
                and corr.get(p["sid"]) == g["sid"] and corr.get(p["oid"]) == g["oid"])

    used = set()
    total = correct = 0
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for g in gt_trips:
        for i, p in enumerate(pred_trips):
            if i in used:
                continue
            if pair_ok(p, g):
                used.add(i)
                total += 1
                ok = matcher.match(p["predicate"], g["predicate"])
                correct += ok
                confusion[g["predicate"]][p["predicate"]] += 1
                break
    return {"pairs_matched": total, "predicate_correct": correct,
            "confusion": {k: dict(v) for k, v in confusion.items()}}


def node_metrics(pred: SceneGraph, gt: SceneGraph, matcher: LabelMatcher) -> dict:
    pairs = match_nodes(pred, gt, matcher)
    return {"n_pred": len(pred.nodes), "n_gt": len(gt.nodes), "matched": len(pairs)}


def grounding_metrics(pred: SceneGraph, gt: SceneGraph, matcher: LabelMatcher,
                      iou_threshold: float = 0.5) -> dict:
    pairs = match_nodes(pred, gt, matcher)
    ious = [iou for _, _, iou in pairs if iou is not None]
    return {
        "evaluated": len(ious),
        "iou_sum": float(sum(ious)),
        "hit_at_thr": sum(1 for v in ious if v >= iou_threshold),
        "threshold": iou_threshold,
    }
