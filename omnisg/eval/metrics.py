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
         "object": label.get(e.object, ""), "confidence": e.confidence}
        for e in graph.edges
    ]
    trips.sort(key=lambda t: -t["confidence"])
    return trips


def correspond_nodes(pred: SceneGraph, gt: SceneGraph, matcher: LabelMatcher,
                     mode: str, iou_threshold: float = 0.5) -> dict[str, str]:
    """按 grounding IoU 建立 pred→gt 节点一对一对应（贪心，IoU 降序）。

    sgdet 额外要求 label 匹配（检测协议里框和类别都得对才算同一实体）；
    sgcls/predcls 仅按 IoU（框视为给定，类别是否正确由各指标自行判定）。
    """
    candidates = []
    for p in pred.nodes:
        for g in gt.nodes:
            iou = _node_grounding_iou(p, g)
            if iou is None or iou < iou_threshold:
                continue
            if mode == "sgdet" and not (matcher.match(p.label, g.label)
                                        or matcher.match(p.raw_label, g.label)):
                continue
            candidates.append((iou, p.id, g.id))
    candidates.sort(reverse=True)
    corr: dict[str, str] = {}
    used_gt: set = set()
    for _, pid, gid in candidates:
        if pid in corr or gid in used_gt:
            continue
        corr[pid] = gid
        used_gt.add(gid)
    return corr


def _triplet_hit(p: dict, g: dict, matcher: LabelMatcher, mode: str,
                 corr: Optional[dict]) -> bool:
    """一条预测三元组是否命中一条 GT 三元组（按协议）。"""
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
    return None


def match_nodes(pred: SceneGraph, gt: SceneGraph, matcher: LabelMatcher) -> list[tuple]:
    """label 匹配 + grounding IoU 择优的贪心节点配对。返回 [(pred_node, gt_node, iou)]。"""
    used = set()
    pairs = []
    for g in gt.nodes:
        best = None
        for p in pred.nodes:
            if p.id in used:
                continue
            if not (matcher.match(p.label, g.label)
                    or matcher.match(p.raw_label, g.label)
                    or matcher.match(p.label, g.raw_label)):
                continue
            iou = _node_grounding_iou(p, g)
            key = -1.0 if iou is None else iou
            if best is None or key > best[2]:
                best = (p, g, key)
        if best:
            used.add(best[0].id)
            pairs.append((best[0], best[1], None if best[2] < 0 else best[2]))
    return pairs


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

    # graph constraint：每个有序 pair 仅保留最高分谓词
    seen_pairs: set = set()
    constrained = []
    for t in ranked:
        key = (t["sid"], t["oid"])
        if key not in seen_pairs:
            seen_pairs.add(key)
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
