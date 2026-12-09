"""Class-agnostic identity-consistency metrics for video tracks vs PVSG masks.

Why class-agnostic: OmniSG labels are open vocabulary, so identity is judged
only from geometry (does one predicted track keep following one GT object?).
Label correctness is judged separately by the human protocol.

Inputs
  pred_tracks : {track_id: {frame: {"mask": HxW bool | None, "bbox": [x,y,w,h] | None}}}
  gt_by_frame : {frame: {object_id: HxW bool mask}}   (see load_gt_masks)

A prediction region is compared with a GT object by mask IoU when it has a
mask, otherwise by box IoU against the GT object's tight box. The counts of
both kinds are reported, so a bbox-only run is never mistaken for a mask run.

Only the keyframes that were actually processed should be evaluated; with a
handful of keyframes these numbers are coarse and need per-video reporting.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Optional

import numpy as np


# ----------------------------------------------------------------- GT loading
def load_gt_masks(mask_dir: str, frames: Iterable[int],
                  allowed_ids: Optional[set[int]] = None,
                  min_area_ratio: float = 0.0) -> dict[int, dict[int, np.ndarray]]:
    """PVSG masks are palette PNGs whose pixel value is the object_id (0 = background)."""
    from PIL import Image

    out: dict[int, dict[int, np.ndarray]] = {}
    for frame in frames:
        path = Path(mask_dir) / f"{int(frame):04d}.png"
        if not path.is_file():
            raise FileNotFoundError(f"missing GT mask for frame {frame}: {path}")
        arr = np.array(Image.open(path))
        if arr.ndim != 2:
            raise ValueError(f"GT mask is not single-channel: {path}")
        objects = {}
        for oid in np.unique(arr):
            oid = int(oid)
            if oid == 0 or (allowed_ids is not None and oid not in allowed_ids):
                continue
            mask = arr == oid
            if mask.sum() / arr.size < min_area_ratio:
                continue
            objects[oid] = mask
        out[int(frame)] = objects
    return out


def thing_ids(pvsg_json: str, video_id: str) -> set[int]:
    data = json.load(open(pvsg_json, encoding="utf-8"))["data"]
    entry = next(v for v in data if v["video_id"] == video_id)
    return {int(o["object_id"]) for o in entry["objects"] if o.get("is_thing")}


# ----------------------------------------------------------------- IoU
def _tight_box(mask: np.ndarray) -> Optional[tuple[int, int, int, int]]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def region_kind(region: dict) -> str:
    if region.get("mask") is not None:
        return "mask"
    return "bbox" if region.get("bbox") else "none"


def region_iou(region: dict, gt_mask: np.ndarray) -> float:
    kind = region_kind(region)
    if kind == "mask":
        mask = region["mask"]
        if mask.shape != gt_mask.shape:
            raise ValueError(f"prediction mask {mask.shape} != GT mask {gt_mask.shape}")
        union = np.logical_or(mask, gt_mask).sum()
        return float(np.logical_and(mask, gt_mask).sum() / union) if union else 0.0
    if kind == "bbox":
        gt_box = _tight_box(gt_mask)
        if gt_box is None:
            return 0.0
        x, y, w, h = region["bbox"]
        px0, py0, px1, py1 = x, y, x + w, y + h
        ix = max(0.0, min(px1, gt_box[2]) - max(px0, gt_box[0]))
        iy = max(0.0, min(py1, gt_box[3]) - max(py0, gt_box[1]))
        inter = ix * iy
        union = (px1 - px0) * (py1 - py0) + (gt_box[2] - gt_box[0]) * (gt_box[3] - gt_box[1]) - inter
        return float(inter / union) if union > 0 else 0.0
    return 0.0


# ----------------------------------------------------------------- metrics
def _ratio(num: float, den: float) -> Optional[float]:
    return round(num / den, 4) if den else None


def evaluate(pred_tracks: dict, gt_by_frame: dict, iou_threshold: float = 0.5) -> dict:
    from scipy.optimize import linear_sum_assignment

    frames = sorted(gt_by_frame)
    n_gt = n_pred = 0
    kinds: Counter = Counter()
    gt_sequence: dict[int, list[tuple[int, str]]] = defaultdict(list)
    pair_frames: Counter = Counter()
    tp = 0

    for frame in frames:
        gts = gt_by_frame[frame]
        gids = sorted(gts)
        tids = [t for t, track in pred_tracks.items() if frame in track]
        n_gt += len(gids)
        n_pred += len(tids)
        for t in tids:
            kinds[region_kind(pred_tracks[t][frame])] += 1
        if not gids or not tids:
            continue
        iou = np.zeros((len(tids), len(gids)))
        for i, t in enumerate(tids):
            for j, g in enumerate(gids):
                iou[i, j] = region_iou(pred_tracks[t][frame], gts[g])
        ok = iou >= iou_threshold
        for i, j in zip(*np.nonzero(ok)):
            pair_frames[(tids[i], gids[j])] += 1
        # one-to-one per-frame assignment among admissible pairs
        rows, cols = linear_sum_assignment(-(ok * (1.0 + iou)))
        for i, j in zip(rows, cols):
            if ok[i, j]:
                tp += 1
                gt_sequence[gids[j]].append((frame, tids[i]))

    # identity switches: a GT object matched to a different track than last time
    id_switches = 0
    per_gt = {}
    for gid, seq in gt_sequence.items():
        seq.sort()
        switches = sum(1 for a, b in zip(seq, seq[1:]) if a[1] != b[1])
        id_switches += switches
        per_gt[gid] = {"matched_frames": len(seq), "switches": switches,
                       "tracks": dict(Counter(t for _, t in seq))}

    # GT-side purity: how often a GT object is followed by its dominant track
    multi = {g: s for g, s in gt_sequence.items() if len(s) >= 2}
    gt_pure = sum(max(Counter(t for _, t in s).values()) for s in multi.values())
    gt_total = sum(len(s) for s in multi.values())

    # track-side purity: how often a track stays on its dominant GT object
    by_track: dict[str, list[int]] = defaultdict(list)
    for gid, seq in gt_sequence.items():
        for _, t in seq:
            by_track[t].append(gid)
    multi_t = {t: g for t, g in by_track.items() if len(g) >= 2}
    tr_pure = sum(max(Counter(g).values()) for g in multi_t.values())
    tr_total = sum(len(g) for g in multi_t.values())

    # IDF1: global one-to-one trajectory assignment maximising matched frames
    idtp = 0
    if pair_frames:
        ts = sorted({t for t, _ in pair_frames})
        gs = sorted({g for _, g in pair_frames})
        m = np.zeros((len(ts), len(gs)))
        for (t, g), c in pair_frames.items():
            m[ts.index(t), gs.index(g)] = c
        rows, cols = linear_sum_assignment(-m)
        idtp = int(m[rows, cols].sum())
    idfp, idfn = n_pred - idtp, n_gt - idtp
    return {
        "iou_threshold": iou_threshold,
        "frames_evaluated": len(frames),
        "gt_detections": n_gt,
        "pred_detections": n_pred,
        "pred_region_kinds": dict(kinds),
        "matched": tp,
        "detection_recall": _ratio(tp, n_gt),
        "detection_precision": _ratio(tp, n_pred),
        "id_switches": id_switches,
        "gt_objects_matched_ge2_frames": len(multi),
        "gt_id_consistency": _ratio(gt_pure, gt_total),
        "track_purity": _ratio(tr_pure, tr_total),
        "idf1": _ratio(2 * idtp, 2 * idtp + idfp + idfn),
        "per_gt_object": {str(k): v for k, v in sorted(per_gt.items())},
    }


# ----------------------------------------------------------------- loaders
def _region(mask_rle: Optional[str], bbox: Optional[list]) -> dict:
    from ..vision.rle import decode_mask

    return {"mask": decode_mask(mask_rle) if mask_rle else None, "bbox": bbox}


def tracks_from_scene_graph(path: str, frames: Iterable[int]) -> dict:
    """OmniSG video SceneGraph JSON: nodes with a video_track grounding."""
    wanted = {int(f) for f in frames}
    graph = json.load(open(path, encoding="utf-8"))
    tracks: dict = {}
    for node in graph.get("nodes", []):
        grounding = node.get("grounding") or {}
        if grounding.get("type") != "video_track":
            continue
        tid = str(node.get("track_id") or node["id"])
        for region in grounding.get("track", []):
            if int(region["frame"]) in wanted:
                tracks.setdefault(tid, {})[int(region["frame"])] = _region(
                    region.get("mask_rle"), region.get("bbox"))
    return tracks


def keyframes_from_frame_graphs(path: str) -> list[int]:
    return sorted(int(f["kf"]["frame"]) for f in json.load(open(path, encoding="utf-8")))


def tracks_from_frame_graphs(path: str, baseline: str) -> dict:
    """Per-frame entities (frame_graphs.json) turned into tracks by a naive rule.

    unique     : every entity is its own track (no identity across frames).
    same_label : identity = (label, rank of the entity among same-label
                 entities in that frame, ordered by box centre x). A naive
                 name-matching baseline that needs no extra model calls.
    """
    if baseline not in ("unique", "same_label"):
        raise ValueError("baseline must be 'unique' or 'same_label'")
    tracks: dict = {}
    for record in json.load(open(path, encoding="utf-8")):
        frame = int(record["kf"]["frame"])
        entities = record.get("entities", [])
        if baseline == "same_label":
            groups: dict[str, list] = defaultdict(list)
            for e in entities:
                groups[str(e["label"]).strip().lower()].append(e)
            ids = {}
            for label, group in groups.items():
                group.sort(key=lambda e: e["box"][0] + e["box"][2] / 2)
                for rank, e in enumerate(group):
                    ids[id(e)] = f"{label}#{rank}"
        for e in entities:
            tid = f"f{frame}:{e['name']}" if baseline == "unique" else ids[id(e)]
            tracks.setdefault(tid, {})[frame] = _region(e.get("mask_rle"), e.get("box"))
    return tracks


# ----------------------------------------------------------------- self-test
def selftest(mask_dir: str, frames: list[int], min_area_ratio: float = 0.0) -> dict:
    """GT as the prediction must give zero switches and IDF1 = 1; a swap must be caught."""
    gt = load_gt_masks(mask_dir, frames, min_area_ratio=min_area_ratio)
    perfect = {str(g): {f: {"mask": gt[f][g], "bbox": None} for f in gt if g in gt[f]}
               for g in {g for f in gt for g in gt[f]}}
    base = evaluate(perfect, gt)
    ok_perfect = base["id_switches"] == 0 and base["idf1"] in (1.0, None)

    # swap the identities of two objects after the midpoint
    ids = sorted(g for g, tr in perfect.items() if len(tr) >= 2)
    swapped, caught = None, None
    if len(ids) >= 2:
        a, b = ids[0], ids[1]
        half = sorted(gt)[len(gt) // 2]
        swapped = {k: dict(v) for k, v in perfect.items()}
        for f in sorted(gt):
            if f >= half and f in perfect[a] and f in perfect[b]:
                swapped[a][f], swapped[b][f] = perfect[b][f], perfect[a][f]
        swap_result = evaluate(swapped, gt)
        caught = swap_result["id_switches"] > 0 or half not in perfect[a] or half not in perfect[b]
    return {"perfect": {k: base[k] for k in ("matched", "id_switches", "idf1", "gt_id_consistency")},
            "perfect_ok": ok_perfect, "swap_detected": caught}
