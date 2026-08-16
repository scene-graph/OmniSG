"""Pointcloud pipeline, steps 1-2: loading + multi-view rendering (M5 route A).

pc_load: reads .ply/.pcd (recognizes the objectId of 3RScan annotated point
clouds -> GT instance fast path; when semseg.v2.json sits in the same
directory, also reads GT labels as segmentation hints); deterministic
downsampling.

pc_render_views: pure-numpy point-splat rendering of M virtual views
(high-elevation ring + top-down; indoor scans have no ceiling, so the camera
sees straight into the room). Each view produces an RGB jpg (for SAM3 / VLM)
and a pixel-to-point index mapping (the bridge for back-projecting 2D masks to
3D, kept in ctx.state, not written to disk). Rendered views and subsequent
artifacts all go to the `<source-stem>_omnisg/` directory.
"""
from __future__ import annotations

from pathlib import Path

from ..core.context import PipelineContext
from ..core.registry import register


@register("pc_load")
def pc_load(ctx: PipelineContext) -> PipelineContext:
    from ..vision import pointcloud as pc

    if not ctx.source_file:
        raise ValueError("pointcloud modality requires ctx.source_file")
    cfg = ctx.config.get("pointcloud") or {}
    data = pc.load_pointcloud(ctx.source_file,
                              max_points=int(cfg.get("max_points", 400_000)),
                              densify_to=int(cfg.get("densify_points", 250_000)))
    ctx.state["pc"] = data
    pc_dir = Path(ctx.source_file).parent / (Path(ctx.source_file).stem + "_omnisg")
    pc_dir.mkdir(parents=True, exist_ok=True)
    ctx.state["pc_dir"] = str(pc_dir)

    n = len(data["points"])
    n_base = data.get("n_base", n)
    gt = data["gt_instance"]
    parts = [f"{n_base:,} vertices" + (f" (surface-densified to {n:,} points)" if n > n_base else "")]
    if data.get("true_colors"):
        parts.append("true appearance colors sampled from mesh texture")
    else:
        parts.append("with colors" if data["colors"] is not None else "no colors")
    if data.get("faces") is not None:
        parts.append(f"{len(data['faces']):,} triangles (viewer solid rendering)")
    if gt is not None:
        n_inst = len(set(int(i) for i in set(gt.tolist())) - {0})
        parts.append(f"GT instance annotations detected ({n_inst} instances)")
    ctx.state["_last_summary"] = ", ".join(parts)
    extent = (data["points"].max(axis=0) - data["points"].min(axis=0)).tolist()
    ctx.state["_last_output"] = {
        "num_points": n, "base_vertices": n_base,
        "has_colors": data["colors"] is not None,
        "true_colors": bool(data.get("true_colors")),
        "has_faces": data.get("faces") is not None,
        "has_gt_instances": gt is not None,
        "extent_m": [round(float(e), 2) for e in extent]}
    return ctx


@register("pc_render_views")
def pc_render_views(ctx: PipelineContext) -> PipelineContext:
    import numpy as np
    from PIL import Image

    from ..vision import pointcloud as pc

    data = ctx.state.get("pc")
    if data is None:
        raise ValueError("pc_render_views requires pc (run pc_load first)")
    cfg = ctx.config.get("pointcloud") or {}
    n_ring = int(cfg.get("ring_views", 8))
    n_top = int(cfg.get("top_views", 1))
    size = int(cfg.get("render_size", 768))
    pc_dir = Path(ctx.state["pc_dir"])

    # triangle faces present -> solid mesh rendering (after ceiling stripping,
    # looking into the room from above is close to a photo; SAM3/VLM
    # recognition is far better than on point splats); no faces -> point splat
    faces = data.get("faces")
    render_faces = None
    if faces is not None:
        render_faces = pc.strip_ceiling_faces(data["points"], faces)
    views = []
    for spec in pc.make_views(data["points"], n_ring=n_ring, n_top=n_top,
                              elevation_deg=58.0 if render_faces is not None else 50.0):
        if render_faces is not None:
            rgb, index_map = pc.render_mesh_view(
                data["points"], data["colors"], render_faces,
                spec["pos"], spec["target"], width=size, height=size)
        else:
            rgb, index_map = pc.render_view(
                data["points"], data["colors"], spec["pos"], spec["target"],
                width=size, height=size)
        path = pc_dir / f"view_{spec['name']}.jpg"
        Image.fromarray(rgb).save(path, quality=90)
        coverage = float((index_map >= 0).mean())
        views.append({"name": spec["name"], "path": str(path),
                      "index_map": index_map, "coverage": coverage})
    ctx.state["views"] = views
    mode_note = "solid mesh, ceiling removed" if render_faces is not None else "point splat"
    ctx.state["_last_summary"] = (
        f"rendered {len(views)} virtual views ({mode_note}, {size}×{size}, "
        f"ring {n_ring} + top-down {n_top}, mean pixel coverage "
        f"{np.mean([v['coverage'] for v in views]):.0%})")
    ctx.state["_last_output"] = {
        "views": [{"name": v["name"], "coverage": round(v["coverage"], 3)}
                  for v in views]}
    return ctx
