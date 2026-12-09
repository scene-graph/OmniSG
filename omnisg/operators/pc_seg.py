"""Pointcloud pipeline, step 3: 3D instance segmentation (M5 route A, three-backend cascade).

config pointcloud.seg selects the backend (default auto):
  gt        -- objectId from 3RScan annotated point clouds (upper-bound mode:
               decouples segmentation error from naming/relation error, for
               evaluation iteration)
  sam3      -- "2D foundation models carried to 3D": VLM scene inventory yields
               a concept list -> SAM3 segments each concept in every rendered
               view -> pixel-to-point mapping back-projects to 3D point sets
               -> greedy cross-view point-set IoU fusion (multi-view voting
               suppresses single-view errors). No CUDA-only 3D network needed
               on Mac; SAM3 concept-segmentation quality already validated in
               the image modality
  geometric -- fallback: floor slab extraction + DBSCAN clustering (no model,
               deterministic, for mock/offline tests)
  auto = gt (annotations present) > sam3 (weights ready) > geometric
"""
from __future__ import annotations

from pathlib import Path

from ..core.context import PipelineContext
from ..core.registry import register
from ..llm import LLMClient, resolve_model

INVENTORY_SYSTEM = """\
You are a 3D scene analyst. You see several rendered views of one indoor
point-cloud scan. List the distinct object concepts present in the scene.

Return ONLY a JSON object:
{"concepts": ["floor", "wall", "table", ...]}

Rules:
- lowercase singular nouns, one per distinct object CLASS (not per instance);
- include architectural elements (floor, wall, door, window) when visible;
- 5-25 concepts; only what is clearly visible."""

INVENTORY_USER = """List the object concepts in this scene inventory. Respond with JSON only."""

_MIN_INSTANCE_POINTS = 1


@register("pc_instance_seg")
def pc_instance_seg(ctx: PipelineContext) -> PipelineContext:
    import numpy as np

    data = ctx.state.get("pc")
    if data is None:
        raise ValueError("pc_instance_seg requires pc (run pc_load first)")
    cfg = ctx.config.get("pointcloud") or {}
    mode = str(cfg.get("seg", "auto"))

    sam3_ready = False
    try:
        from ..vision import sam3_backend  # noqa: F401

        sam3_cfg = ctx.config.get("sam3") or {}
        sam3_ready = (Path(sam3_cfg.get("checkpoint_dir") or "checkpoints/sam3")
                      / "config.json").exists()
    except ImportError:
        pass

    if mode == "auto":
        if data["gt_instance"] is not None:
            mode = "gt"
        elif sam3_ready and resolve_model(ctx.model,ctx.config.get("registry")).get("provider")!="mock":
            mode = "sam3"
        else:
            mode = "geometric"

    if mode == "gt":
        instances = _seg_gt(data)
    elif mode == "sam3":
        instances = _seg_sam3(ctx, data, cfg)
        if not instances:  # if SAM3 finds nothing, degrade; never silently emit an empty graph
            fb = "gt" if data["gt_instance"] is not None else "geometric"
            ctx.state.setdefault("warnings", []).append(
                f"SAM3 multi-view segmentation detected no instances (concept list: "
                f"{ctx.state.get('scene_concepts')}), fell back to {fb}")
            instances = _seg_gt(data) if fb == "gt" else _seg_geometric(data, cfg)
            mode = f"sam3→{fb}"
    else:
        instances = _seg_geometric(data, cfg)

    # shared post-processing: filter small instances, build per-point instance mapping
    instances = [inst for inst in instances
                 if len(inst["point_idx"]) >= _MIN_INSTANCE_POINTS]
    instance_of_point = np.full(len(data["points"]), -1, dtype=np.int32)
    for i, inst in enumerate(instances):
        inst["id"] = i
        instance_of_point[inst["point_idx"]] = i
    ctx.state["instances"] = instances
    ctx.state["instance_of_point"] = instance_of_point
    ctx.state["seg_mode"] = mode

    covered = float((instance_of_point >= 0).mean())
    notes = {"gt": "GT annotations (upper-bound mode)",
             "sam3": "SAM3 multi-view concept segmentation + cross-view fusion",
             "geometric": "geometric clustering (ground extraction + DBSCAN)"}
    if mode.startswith("sam3→"):
        mode_note = f"SAM3 detected nothing, fell back to {notes[mode.split('→')[1]]}"
    else:
        mode_note = notes[mode]
    ctx.state["_last_summary"] = (
        f"instance segmentation: {len(instances)} instances ({mode_note}, point coverage {covered:.0%})")
    ctx.state["_last_output"] = {
        "mode": mode, "num_instances": len(instances),
        "coverage": round(covered, 3),
        "instances": [{"id": i["id"], "points": int(len(i["point_idx"])),
                       "hint": i.get("hint")} for i in instances]}
    return ctx


def _seg_gt(data) -> list[dict]:
    import numpy as np

    gt = data["gt_instance"]
    labels = data.get("gt_labels") or {}
    instances = []
    for oid in np.unique(gt):
        if oid <= 0:  # 0 = unannotated
            continue
        idx = np.nonzero(gt == oid)[0]
        instances.append({"point_idx": idx, "hint": labels.get(int(oid))})
    return instances


def _seg_sam3(ctx: PipelineContext, data, cfg) -> list[dict]:
    import numpy as np

    from ..vision import pointcloud as pc
    from ..vision import sam3_backend

    views = ctx.state.get("views")
    if not views:
        raise ValueError("seg=sam3 requires rendered views (run pc_render_views)")
    sam3_cfg = ctx.config.get("sam3") or {}

    # (1) VLM scene inventory (2 most informative views)
    entry = resolve_model(ctx.model, ctx.config.get("registry"))
    client = LLMClient(entry)
    probe = sorted(views, key=lambda v: -v["coverage"])[:2]
    raw = client.chat_json(INVENTORY_SYSTEM, INVENTORY_USER,
                           images=[v["path"] for v in probe])
    concepts = [str(c).strip().lower() for c in raw.get("concepts", []) if c][:25]
    ctx.state["scene_concepts"] = concepts

    # (2) per-concept x per-view SAM3 segmentation -> back-project to 3D point-set candidates
    seg_views = views[:int(cfg.get("seg_views", 5))] + [views[-1]]
    seg_views = list({v["name"]: v for v in seg_views}.values())
    candidates = []  # (concept, point_idx, score)
    for concept in concepts:
        for view in seg_views:
            insts = sam3_backend.segment_concept(
                view["path"], concept,
                # rendered views are not real photos; SAM3 confidence runs
                # uniformly low -> dedicated relaxed threshold
                score_threshold=float(cfg.get("sam3_score_threshold", 0.35)),
                device=sam3_cfg.get("device", "auto"),
                checkpoint_dir=sam3_cfg.get("checkpoint_dir"))
            for inst in insts:
                idx = pc.backproject_mask(inst["mask"], view["index_map"])
                if len(idx) >= _MIN_INSTANCE_POINTS:
                    candidates.append((concept, idx, float(inst["score"])))

    # (3) cross-view fusion: largest candidates first; same concept with
    #    IoU>=0.25 merges in (same object across views), cross-concept
    #    IoU>=0.6 is treated as a duplicate and dropped (one object hit by
    #    two concepts)
    candidates.sort(key=lambda c: -len(c[1]))
    merged: list[dict] = []
    for concept, idx, score in candidates:
        placed = False
        for inst in merged:
            inter = np.intersect1d(idx, inst["point_idx"], assume_unique=True)
            iou = len(inter) / (len(idx) + len(inst["point_idx"]) - len(inter))
            if inst["hint"] == concept and iou >= 0.25:
                inst["point_idx"] = np.union1d(inst["point_idx"], idx)
                placed = True
                break
            if inst["hint"] != concept and iou >= 0.6:
                placed = True  # duplicate concept hit same object; keep the earlier, larger one
                break
        if not placed:
            merged.append({"point_idx": idx, "hint": concept})
    return merged


def _seg_geometric(data, cfg) -> list[dict]:
    import numpy as np

    from ..vision import pointcloud as pc

    points = data["points"]
    extent = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
    eps = float(cfg.get("cluster_eps", max(0.04, extent * 0.012)))
    min_pts = int(cfg.get("cluster_min_points", 20))

    # floor slab: thin horizontal layer at the lowest level becomes its own
    # instance (never fuses with furniture it touches)
    z = points[:, 2]
    z_floor = float(np.percentile(z, 1))
    floor_mask = z < z_floor + 0.06
    instances = []
    if floor_mask.sum() >= _MIN_INSTANCE_POINTS:
        instances.append({"point_idx": np.nonzero(floor_mask)[0], "hint": "floor"})
    rest_idx = np.nonzero(~floor_mask)[0]
    if len(rest_idx):
        labels = pc.cluster_dbscan(points[rest_idx], eps=eps, min_points=min_pts)
        for lab in np.unique(labels):
            if lab < 0:
                continue
            instances.append({"point_idx": rest_idx[labels == lab], "hint": None})
    return instances
