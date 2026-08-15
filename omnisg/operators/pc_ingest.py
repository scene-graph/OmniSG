"""Pointcloud pipeline, steps 1-2: 加载 + 多视角渲染（M5 路线A）。

pc_load：读 .ply/.pcd（识别 3RScan 标注点云的 objectId → GT 实例快速路径，
semseg.v2.json 同目录时一并读 GT label 作为分割提示）；确定性降采样。

pc_render_views：纯 numpy 点 splat 渲染 M 个虚拟视角（高仰角环绕 + 俯视，
室内扫描无天花板可直接看进室内），每视角产出 RGB jpg（供 SAM3 / VLM）与
像素→点索引映射（2D mask 反投影回 3D 的桥梁，存 ctx.state 不落盘）。
渲染图与后续 artifacts 统一写 `<源文件名>_omnisg/` 目录。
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

    # 有三角面 → 实心 mesh 渲染（剔除天花板后从高处看进室内，观感接近照片，
    # SAM3/VLM 识别率远高于点阵 splat）；无面 → 点 splat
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
