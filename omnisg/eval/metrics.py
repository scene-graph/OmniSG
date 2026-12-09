"""Evaluation metric implementations (OmniSG-Design.md §8.1). Web and CLI share this implementation."""
from __future__ import annotations

from collections import defaultdict
from typing import Optional

from ..core.schema import SceneGraph
from .matcher import LabelMatcher

DEFAULT_KS = [20, 50, 100]

# Protocols that require grounding correspondence constraints (mirrors classic SGG protocols; see the eval page's metric notes)
IOU_MODES = {"sgdet", "sgcls", "predcls"}


# ---------------------------------------------------------------- helpers

def _triplets(graph: SceneGraph) -> list[dict]:
    """graph → edge entries (with node ids and labels), sorted by confidence descending."""
    label = {n.id: n.label for n in graph.nodes}
    trips = [
        {"sid": e.subject, "oid": e.object,
         "subject": label.get(e.subject, ""), "predicate": e.predicate,
         "object": label.get(e.object, ""), "confidence": e.confidence,
         "time_range": e.time_range}  # video: time interval during which the relation holds
        for e in graph.edges
    ]
    trips.sort(key=lambda t: -t["confidence"])
    return trips


def _assign_one_to_one(n_pred: int, n_gt: int,
                       weights: dict[tuple[int, int], float]) -> list[tuple[int, int]]:
    """One-to-one maximum weight assignment using the Hungarian algorithm.

    weights contains only permitted (i, j) pairs; the weight is designed as
    1 + iou, so pairing count is maximized first, total IoU second (greedy gets
    misassigned by the "one prediction covers two GTs" configuration: the high-IoU
    pair grabs the slot first and the other prediction is squeezed out unmatched).

    Dummy columns represent unmatched predictions. They keep the assignment
    rectangular and let the algorithm maximize valid matches without SciPy.
    """
    if not weights:
        return []
    # Rectangular Hungarian algorithm (rows <= columns). Invalid real edges are
    # more expensive than an unmatched dummy; valid edges have negative cost.
    column_count = n_gt + n_pred
    invalid_cost = max(1.0, sum(abs(float(w)) for w in weights.values()) + 1.0)
    costs = [[0.0] * column_count for _ in range(n_pred)]
    for i in range(n_pred):
        for j in range(n_gt):
            costs[i][j] = -float(weights[(i, j)]) if (i, j) in weights else invalid_cost

    u = [0.0] * (n_pred + 1)
    v = [0.0] * (column_count + 1)
    matched_row = [0] * (column_count + 1)
    previous_col = [0] * (column_count + 1)
    for row in range(1, n_pred + 1):
        matched_row[0] = row
        current_col = 0
        min_cost = [float("inf")] * (column_count + 1)
        used = [False] * (column_count + 1)
        while True:
            used[current_col] = True
            current_row = matched_row[current_col]
            delta = float("inf")
            next_col = 0
            for col in range(1, column_count + 1):
                if used[col]:
                    continue
                reduced = costs[current_row - 1][col - 1] - u[current_row] - v[col]
                if reduced < min_cost[col]:
                    min_cost[col] = reduced
                    previous_col[col] = current_col
                if min_cost[col] < delta:
                    delta, next_col = min_cost[col], col
            for col in range(column_count + 1):
                if used[col]:
                    u[matched_row[col]] += delta
                    v[col] -= delta
                else:
                    min_cost[col] -= delta
            current_col = next_col
            if matched_row[current_col] == 0:
                break
        while True:
            prior = previous_col[current_col]
            matched_row[current_col] = matched_row[prior]
            current_col = prior
            if current_col == 0:
                break

    row_to_col = {matched_row[col] - 1: col - 1
                  for col in range(1, column_count + 1) if matched_row[col]}
    return [(i, j) for i, j in row_to_col.items() if j < n_gt and (i, j) in weights]


def correspond_nodes(pred: SceneGraph, gt: SceneGraph, matcher: LabelMatcher,
                     mode: str, iou_threshold: float = 0.5) -> dict[str, str]:
    """Build one-to-one pred→gt node correspondence by grounding IoU (Hungarian optimal assignment).

    sgdet additionally requires a label match (in the detection protocol both box
    and class must be right to count as the same entity); sgcls/predcls use IoU
    only (boxes are treated as given; class correctness is judged by each metric itself).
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
            weights[(i, j)] = 1.0 + iou  # pairing count first, IoU second
    assign = _assign_one_to_one(len(pred.nodes), len(gt.nodes), weights)
    return {pred.nodes[i].id: gt.nodes[j].id for i, j in assign}


def _time_compatible(p: dict, g: dict) -> bool:
    """Video: when both pred and gt carry time_range, require the intervals to
    intersect (otherwise same-named relations from different periods get crossed —
    "chasing[0-1]" should not hit GT "chasing[6-9]"). If either side lacks time
    info, no temporal constraint is applied (image/text unaffected)."""
    a, b = p.get("time_range"), g.get("time_range")
    if not a or not b:
        return True
    return min(a[1], b[1]) - max(a[0], b[0]) > 0


def _triplet_hit(p: dict, g: dict, matcher: LabelMatcher, mode: str,
                 corr: Optional[dict]) -> bool:
    """Whether one predicted triplet hits one GT triplet (per protocol)."""
    if not _time_compatible(p, g):
        return False
    if mode == "phrase":  # label level: matching all three labels suffices, no localization constraint
        return (matcher.match(p["subject"], g["subject"])
                and matcher.match(p["predicate"], g["predicate"])
                and matcher.match(p["object"], g["object"]))
    # localization-constrained protocols: both endpoint nodes must correspond to GT nodes
    if corr is None or corr.get(p["sid"]) != g["sid"] or corr.get(p["oid"]) != g["oid"]:
        return False
    if not matcher.match(p["predicate"], g["predicate"]):
        return False
    if mode == "predcls":  # classes are treated as given; judge the predicate only
        return True
    # sgcls / sgdet: both endpoint classes must also be correct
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
    """Union IoU of two sets of character spans."""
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
    """IoU of two [t0, t1] time intervals."""
    if not a or not b or len(a) != 2 or len(b) != 2:
        return None
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else None


def _track_range(g) -> Optional[list]:
    """The track's time range (prefer time_range, otherwise derive it from frame regions)."""
    if g.time_range:
        return g.time_range
    times = [r.time for r in g.track if r.time is not None]
    return [min(times), max(times)] if times else None


def _track_iou(gp, gg) -> Optional[float]:
    """Video st-IoU = time-interval IoU × mean spatial IoU over paired frames.

    Spatial part: take the sparser track as the reference; for each region find
    the other side's nearest frame (time difference ≤0.5s, or frame-number
    difference ≤5 when there is no time field), preferring mask IoU with bbox IoU
    as fallback; regions with no counterpart count 0. This aligns fairly even when
    pred is a sparse keyframe track and gt is dense per-frame annotation.
    """
    ta = [r for r in gp.track if r.bbox or r.mask_rle]
    tb = [r for r in gg.track if r.bbox or r.mask_rle]
    t_iou = _time_iou(_track_range(gp), _track_range(gg))
    if not ta or not tb:
        return t_iou  # no frame regions: degenerate to pure temporal IoU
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
            continue  # no counterpart frame; counts 0
        iou = _mask_iou(r.mask_rle, nearest.mask_rle)
        if iou is None:
            iou = _box_iou(r.bbox, nearest.bbox) or 0.0
        total += iou
    spatial = total / len(ta)
    return spatial * t_iou if t_iou is not None else spatial


def _clip_polygon(subject: list, clip: list) -> list:
    """Sutherland–Hodgman: convex polygon clipping (vertices counter-clockwise)."""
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
    """The four xy-plane corners of an upright OBB (counter-clockwise)."""
    import math

    hx, hy = size[0] / 2, size[1] / 2
    c, s = math.cos(yaw), math.sin(yaw)
    corners = []
    for dx, dy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)):
        corners.append((center[0] + dx * c - dy * s,
                        center[1] + dx * s + dy * c))
    return corners


def _obb3d_iou(a, b) -> Optional[float]:
    """3D IoU of upright (yaw-only) OBBs: z-axis interval overlap × rotated-rectangle intersection area."""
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
    """One-to-one node pairing by label match + grounding IoU (Hungarian optimal assignment).

    Returns [(pred_node, gt_node, iou|None)]; label pairings without grounding
    count as well (IoU recorded as None). The weight design guarantees pairing
    count first, total IoU second.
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
    """Whether the predicted triplet's subject/object pair corresponds to the GT triplet's pair (per protocol)."""
    if mode == "phrase":
        return (matcher.match(p["subject"], g["subject"])
                and matcher.match(p["object"], g["object"]))
    return (corr is not None
            and corr.get(p["sid"]) == g["sid"] and corr.get(p["oid"]) == g["oid"])


def triplet_scores(pred: SceneGraph, gt: SceneGraph, matcher: LabelMatcher,
                   mode: str, corr: Optional[dict],
                   ks: list[int] = DEFAULT_KS) -> dict:
    """Per-sample, per-protocol counts for the four triplet metrics (ratios are computed after aggregation in evaluate).

    - recall (R@K, graph constraint): for each (subject, object) pair keep only
      the highest-confidence predicate prediction, rank and take the top K, then
      match one-to-one greedily against GT;
    - ng_recall (No Graph Constraint R@K): no per-pair top-1 filtering — all
      predicate candidates enter the top K, and a GT hit is a membership test
      (does not consume a slot);
    - topk_accuracy (A@K): treat the pair as given — first filter to predictions
      whose pair corresponds to some GT pair, take the top K within that subset,
      and judge whether the GT predicate is hit (mirrors SGB's A@K);
    - per_predicate: graph-constraint hits grouped by GT predicate (for mR@K macro-averaging).
    """
    ranked = _triplets(pred)
    gt_trips = _triplets(gt)

    # graph constraint: keep only the highest-scoring predicate per ordered pair.
    # Video extension: multiple predicates on the same pair whose time intervals
    # are disjoint (holding[2,5] and throwing[5,6] are different states in
    # different periods) do not conflict and may all be kept;
    # edges without time info retain the classic top-1 semantics.
    accepted_ranges: dict = {}
    constrained = []
    for t in ranked:
        key = (t["sid"], t["oid"])
        prev = accepted_ranges.setdefault(key, [])
        conflict = any(_time_compatible(t, {"time_range": tr}) for tr in prev)
        if not conflict:
            prev.append(t.get("time_range"))
            constrained.append(t)
    # A@K candidates: predictions whose pair corresponds to any GT pair (pairs treated as given, re-ranked)
    given_pair = [p for p in ranked
                  if any(_pair_ok(p, g, matcher, mode, corr) for g in gt_trips)]

    k_labels = [(str(k), k) for k in sorted(set(ks))] + [("all", len(ranked))]
    out = {"gt_total": len(gt_trips),
           "recall": {}, "ng_recall": {}, "topk_accuracy": {},
           "per_predicate": {}}
    for klabel, k in k_labels:
        # R@K: graph constraint + one-to-one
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
        # ng-R@K: unconstrained membership test
        topn = ranked[:k] if k else []
        out["ng_recall"][klabel] = sum(
            any(_triplet_hit(p, g, matcher, mode, corr) for p in topn)
            for g in gt_trips)
        # A@K: top K within the given-pair subset
        topa = given_pair[:k] if k else []
        out["topk_accuracy"][klabel] = sum(
            any(_pair_ok(p, g, matcher, mode, corr)
                and matcher.match(p["predicate"], g["predicate"]) for p in topa)
            for g in gt_trips)
    return out


def predicate_metrics(pred: SceneGraph, gt: SceneGraph, matcher: LabelMatcher,
                      mode: str = "phrase", corr: Optional[dict] = None) -> dict:
    """Given that the subject/object pairing is correct, is the predicate correct + confusion counts.
    phrase mode pairs by label; localization protocols pair by node correspondence (corr), removing same-name instance confusion."""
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
