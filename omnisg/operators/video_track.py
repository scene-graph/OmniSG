"""Video pipeline, step 3: cross-frame identity association + SAM2 dense propagation track.

"Detect <-> propagate" alternation (OmniSG-Design.md §4.3):
  (1) Entity detections at keyframe k (per_frame_sg coarse boxes) are greedily
      IoU-matched against masks SAM2 propagated from k-1 -- the propagated mask
      itself is the strongest cross-frame identity evidence, with no reliance
      on text-label matching (two dogs will not get crossed);
  (2) Unmatched detection = new object entering: first run one per-entity
      precise localization (_locate_one, representative point on the object
      surface), then register it into the SAM2 video session via point prompt;
  (3) Objects whose propagated mask is lost (occlusion/drift) but whose
      detection matches by name: re-anchor with this frame's detection so the
      track continues;
  (4) After the last keyframe, keep propagating to the end of the clip so the
      track covers the whole video.

When SAM2 weights are not ready, degrade to sparse association: greedy matching
across keyframes by "stable entity name -> label + coarse-box IoU"; tracks then
contain only keyframe coarse boxes (no masks).
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from ..core.context import PipelineContext
from ..core.registry import register
from ..llm import LLMClient, resolve_model
from .image_ground import _iou, _locate_one

# IoU matching thresholds between propagated masks and detection coarse boxes;
# relaxed when corroborated by a matching name
_IOU_MATCH = 0.2
_IOU_MATCH_NAMED = 0.05


def _mask_bbox(mask) -> Optional[list[float]]:
    import numpy as np

    ys, xs = np.where(mask)
    if not len(xs):
        return None
    return [round(float(xs.min()), 1), round(float(ys.min()), 1),
            round(float(xs.max() - xs.min()), 1), round(float(ys.max() - ys.min()), 1)]


def _new_node(uid: int, det: dict, next_uid: list[int]) -> dict:
    next_uid[0] = uid + 1
    return {"uid": uid, "name": det["name"], "labels": Counter([det["label"]]),
            "attributes": list(det.get("attributes") or []), "track": []}


def _merge_det(node: dict, det: dict) -> None:
    node["labels"][det["label"]] += 1
    for a in det.get("attributes") or []:
        if a not in node["attributes"]:
            node["attributes"].append(a)


@register("track_associate")
def track_associate(ctx: PipelineContext) -> PipelineContext:
    frame_graphs = ctx.state.get("frame_graphs")
    info = ctx.state.get("video_info") or {}
    if not frame_graphs:
        raise ValueError("track_associate requires frame_graphs (run per_frame_sg first)")

    video_cfg = ctx.config.get("video") or {}
    sam2_cfg = ctx.config.get("sam2") or {}
    entry = resolve_model(ctx.model, ctx.config.get("registry"))
    client = LLMClient(entry)
    width, height = int(info.get("width") or 0), int(info.get("height") or 0)

    # grounding backend (mirrors the image three-way choice):
    #   vlm  -- sparse association, keyframe coarse boxes only, no local model
    #   sam2 -- VLM point+box joint prompt registration -> SAM2 video propagation (default)
    #   sam3 -- SAM3 concept segmentation yields whole-object mask as seed
    #          (avoids the part/whole ambiguity of point prompts)
    #          -> SAM2 video propagation; falls back to sam2 seeds if SAM3 not ready
    ground = str(video_cfg.get("ground", "sam2"))
    if video_cfg.get("no_propagation"):
        ground = "vlm"
    dense_ok = False
    if ground in ("sam2", "sam3"):
        try:
            from ..vision import sam2_video

            dense_ok = sam2_video.available(sam2_cfg.get("checkpoint_dir"))
        except ImportError:
            dense_ok = False
    if ground == "sam3":
        from pathlib import Path

        sam3_cfg = ctx.config.get("sam3") or {}
        if not (Path(sam3_cfg.get("checkpoint_dir") or "checkpoints/sam3")
                / "config.json").exists():
            ctx.state.setdefault("warnings", []).append(
                "SAM3 weights not ready; video seeding fell back to sam2 (VLM point+box)")
            ground = "sam2"

    mode = "dense"
    if dense_ok:
        try:
            nodes, assign, stride, weak_seeds = _dense_associate(
                ctx, frame_graphs, client, width, height, video_cfg, sam2_cfg, ground)
        except Exception as exc:  # propagation failure must not sink the pipeline; go sparse
            ctx.state.setdefault("warnings", []).append(
                f"SAM2 video propagation failed, downgraded to sparse association: {exc}")
            nodes, assign = _sparse_associate(ctx, frame_graphs, client, width, height)
            mode, stride, weak_seeds = "sparse", None, 0
    else:
        nodes, assign = _sparse_associate(ctx, frame_graphs, client, width, height)
        mode, stride, weak_seeds = "sparse", None, 0

    ctx.state["tracks"] = nodes
    ctx.state["entity_assign"] = assign
    ctx.state["track_mode"] = mode

    n_masked = sum(1 for nd in nodes if any(r.get("mask_rle") for r in nd["track"]))
    total_regions = sum(len(nd["track"]) for nd in nodes)
    if mode == "dense":
        seed_note = {"sam2": "VLM point+box seeds", "sam3": "SAM3 mask seeds"}[ground]
        ctx.state["_last_summary"] = (
            f"identity association: {len(nodes)} objects ({seed_note} + SAM2 dense "
            f"propagation, stride={stride}, mask track {n_masked}/{len(nodes)}, "
            f"{total_regions} frame regions total"
            + (f"; {weak_seeds} weak seeds flagged" if weak_seeds else "") + ")")
    else:
        ctx.state["_last_summary"] = (
            f"identity association: {len(nodes)} objects (sparse association: keyframe coarse boxes, "
            f"SAM2 disabled, {total_regions} frame regions total)")
    ctx.state["_last_output"] = {
        "mode": mode,
        "nodes": [{"uid": nd["uid"], "name": nd["name"],
                   "label": nd["labels"].most_common(1)[0][0],
                   "track_len": len(nd["track"])} for nd in nodes]}
    return ctx


# ------------------------------------------------------------------ dense mode
def _dense_associate(ctx, frame_graphs, client, width, height, video_cfg,
                     sam2_cfg, ground: str = "sam2"):
    from ..vision import rle as rle_codec
    from ..vision.sam2_video import VideoTracker

    tracker = VideoTracker(
        ctx.source_file,
        stride=int(video_cfg.get("propagate_stride", 1)),
        device=sam2_cfg.get("device", "auto"),
        checkpoint_dir=sam2_cfg.get("checkpoint_dir"))
    mask_stride = int(video_cfg.get("mask_stride", 1))
    sam3_cfg = ctx.config.get("sam3") or {}
    weak_seeds = [0]  # seed QC: count of registered masks badly detached from detection box

    next_uid = [1]
    nodes_by_obj: dict[int, dict] = {}
    assign: dict[tuple[int, str], int] = {}
    # dense_idx -> {obj_id: (bbox, rle)}; raw masks kept only for the current
    # keyframe, for matching
    regions: dict[int, dict[int, tuple]] = {}

    def _ingest(seg) -> None:
        """Consume propagation results as a stream: RLE-compress while
        propagating; raw masks never persist."""
        for d_idx, per_obj in seg:
            entry = {}
            for obj_id, mask in per_obj.items():
                if mask is None:
                    continue
                bbox = _mask_bbox(mask)
                if bbox is None:
                    continue
                keep_rle = (d_idx % mask_stride == 0)
                entry[obj_id] = (bbox, rle_codec.encode_mask(mask) if keep_rle else None)
            regions[d_idx] = entry

    def _sam3_seed_mask(det: dict, kf: dict):
        """SAM3 concept segmentation -> IoU disambiguation against the detection
        coarse box -> whole-object seed mask."""
        from ..vision import sam3_backend

        concept = det.get("label") or det.get("name") or ""
        if not concept:
            return None
        insts = sam3_backend.segment_concept(
            kf["path"], concept,
            score_threshold=float(sam3_cfg.get("score_threshold", 0.4)),
            device=sam3_cfg.get("device", "auto"),
            checkpoint_dir=sam3_cfg.get("checkpoint_dir"))
        if not insts:
            return None
        ref = det.get("box")
        if ref and len(insts) > 1:
            def score(inst):
                x0, y0, x1, y1 = inst["box"]
                return _iou(ref, [x0, y0, x1 - x0, y1 - y0])
            best = max(insts, key=score)
            if score(best) < 0.1:
                # multiple instances of the concept but none matches the
                # coarse box; better none than wrong
                return None
            return best["mask"]
        return insts[0]["mask"]

    def _register(det: dict, kf: dict, d_idx: int, obj_id: Optional[int] = None) -> Optional[int]:
        """Register (or re-anchor) one object; returns obj_id.

        Seed priority: SAM3 whole-object mask (ground=sam3) > VLM point+box
        joint prompt (box constrains extent, point removes part/whole
        granularity ambiguity) > coarse box. After registration run seed QC:
        if the mask bounding box has too low an IoU with the detection coarse
        box, record a weak seed (silently accepted bad seeds are the main
        source of label-region misalignment).
        """
        seed_mask = _sam3_seed_mask(det, kf) if ground == "sam3" else None
        point = box = None
        if seed_mask is None:
            r = _locate_one(client, kf["path"], det, width, height)
            if r:
                point = r["point"] or (r["box"][0] + r["box"][2] / 2,
                                       r["box"][1] + r["box"][3] / 2)
                box = r["box"]
            elif det.get("box"):  # precise localization failed: fall back to coarse box
                b = det["box"]
                point, box = (b[0] + b[2] / 2, b[1] + b[3] / 2), b
            if point is None:
                return None
        oid = obj_id if obj_id is not None else next_uid[0]
        mask = tracker.add_object(oid, d_idx, point=point, box=box, mask=seed_mask)
        if obj_id is None:
            nodes_by_obj[oid] = _new_node(oid, det, next_uid)
        if mask is not None:
            bbox = _mask_bbox(mask)
            ref = det.get("box") or box
            if bbox and ref and _iou(bbox, ref) < 0.05:
                weak_seeds[0] += 1  # seed badly detached from detection: likely tracking something else
            regions.setdefault(d_idx, {})[oid] = (
                bbox, rle_codec.encode_mask(mask))
        return oid

    prev_dense: Optional[int] = None
    for fi, fg in enumerate(frame_graphs):
        kf = fg["kf"]
        d_idx = tracker.dense_index_of(kf["frame"])
        if nodes_by_obj and prev_dense is not None and d_idx > prev_dense:
            _ingest(tracker.propagate(prev_dense, d_idx - prev_dense))

        current = regions.get(d_idx, {})  # obj_id -> (bbox, rle)
        detections = fg["entities"]
        matched_det: set[int] = set()
        matched_obj: set[int] = set()

        # (0) unique-name bidirectional matching first: the VLM is required to
        #    use stable entity names across frames, so when a name is unique on
        #    both the detection side and the node side, match directly (greedy
        #    IoU could misassign a detection to a neighboring object's
        #    propagated mask, creating duplicate nodes); when the propagated
        #    mask is lost or fully detached from the detection coarse box
        #    (drift), re-anchor with this frame's detection
        det_name_count = Counter(det["name"] for det in detections)
        node_name_count = Counter(nd["name"] for nd in nodes_by_obj.values())
        node_of_name = {nd["name"]: oid for oid, nd in nodes_by_obj.items()
                        if node_name_count[nd["name"]] == 1}
        for i, det in enumerate(detections):
            if det_name_count[det["name"]] != 1:
                continue
            obj_id = node_of_name.get(det["name"])
            if obj_id is None or obj_id in matched_obj:
                continue
            reg = current.get(obj_id)
            drifted = (reg is None or (det.get("box")
                                       and _iou(det["box"], reg[0]) < _IOU_MATCH_NAMED))
            if drifted and _register(det, kf, d_idx, obj_id=obj_id) is None:
                continue
            matched_det.add(i)
            matched_obj.add(obj_id)
            _merge_det(nodes_by_obj[obj_id], det)
            assign[(fi, det["name"])] = obj_id

        # (1) greedy IoU matching between remaining detections and propagated masks
        candidates = []
        for i, det in enumerate(detections):
            if i in matched_det or not det.get("box"):
                continue
            for obj_id, (bbox, _) in current.items():
                if obj_id in matched_obj:
                    continue
                iou = _iou(det["box"], bbox)
                named = det["name"] == nodes_by_obj[obj_id]["name"]
                if iou >= _IOU_MATCH or (named and iou >= _IOU_MATCH_NAMED):
                    candidates.append((iou + (0.05 if named else 0.0), i, obj_id))
        candidates.sort(reverse=True)
        for _, i, obj_id in candidates:
            if i in matched_det or obj_id in matched_obj:
                continue
            matched_det.add(i)
            matched_obj.add(obj_id)
            _merge_det(nodes_by_obj[obj_id], detections[i])
            assign[(fi, detections[i]["name"])] = obj_id

        # objects missed by IoU but matched by entity name -> re-anchor (both
        # propagation loss and drift get corrected by this frame's detection,
        # no duplicate nodes); genuinely new objects -> register
        unmatched_by_name = {nodes_by_obj[o]["name"]: o for o in nodes_by_obj
                             if o not in matched_obj}
        news = [(i, det) for i, det in enumerate(detections) if i not in matched_det]
        for i, det in news:
            if det["name"] in unmatched_by_name:
                obj_id = unmatched_by_name.pop(det["name"])
                if _register(det, kf, d_idx, obj_id=obj_id) is not None:
                    _merge_det(nodes_by_obj[obj_id], det)
                    assign[(fi, det["name"])] = obj_id
            else:
                obj_id = _register(det, kf, d_idx)
                if obj_id is not None:
                    assign[(fi, det["name"])] = obj_id
        prev_dense = d_idx

    if nodes_by_obj and prev_dense is not None and prev_dense < tracker.num_frames - 1:
        _ingest(tracker.propagate(prev_dense, None))  # tail segment: propagate to end of clip

    # regions -> time-ordered track per object
    for d_idx in sorted(regions):
        meta = tracker.frames_meta[d_idx]
        for obj_id, (bbox, rle) in regions[d_idx].items():
            node = nodes_by_obj.get(obj_id)
            if node is None:
                continue
            node["track"].append({"frame": meta["frame"], "time": meta["time"],
                                  "bbox": bbox, "mask_rle": rle})
    nodes = [nodes_by_obj[o] for o in sorted(nodes_by_obj)]
    return nodes, assign, tracker.stride, weak_seeds[0]


# ----------------------------------------------------------------- sparse mode
def _sparse_associate(ctx, frame_graphs, client, width, height):
    next_uid = [1]
    nodes: list[dict] = []
    assign: dict[tuple[int, str], int] = {}
    last_box: dict[int, list] = {}

    def _label_of(node):
        return node["labels"].most_common(1)[0][0]

    for fi, fg in enumerate(frame_graphs):
        kf = fg["kf"]
        taken: set[int] = set()
        news = []
        for det in fg["entities"]:
            # (1) direct match on stable entity name; (2) same label + greedy coarse-box IoU
            hit = next((nd for nd in nodes
                        if nd["uid"] not in taken and nd["name"] == det["name"]), None)
            if hit is None and det.get("box"):
                cands = [(nd, _iou(det["box"], last_box.get(nd["uid"], [0, 0, 0, 0])))
                         for nd in nodes
                         if nd["uid"] not in taken and _label_of(nd) == det["label"]]
                cands = [(nd, s) for nd, s in cands if s >= 0.1]
                if cands:
                    hit = max(cands, key=lambda c: c[1])[0]
            if hit is not None:
                taken.add(hit["uid"])
                _merge_det(hit, det)
                assign[(fi, det["name"])] = hit["uid"]
                if det.get("box"):
                    hit["track"].append({"frame": kf["frame"], "time": kf["time"],
                                         "bbox": det["box"], "mask_rle": None})
                    last_box[hit["uid"]] = det["box"]
            else:
                news.append(det)

        # new objects: run one precise localization at the first-appearance frame
        # (in parallel), coarse box as fallback
        with ThreadPoolExecutor(max_workers=4) as pool:
            located = list(pool.map(
                lambda d: _locate_one(client, kf["path"], d, width, height), news))
        for det, r in zip(news, located):
            node = _new_node(next_uid[0], det, next_uid)
            box = (r["box"] if r else None) or det.get("box")
            if box:
                node["track"].append({"frame": kf["frame"], "time": kf["time"],
                                      "bbox": box, "mask_rle": None})
                last_box[node["uid"]] = box
            nodes.append(node)
            assign[(fi, det["name"])] = node["uid"]
    return nodes, assign
