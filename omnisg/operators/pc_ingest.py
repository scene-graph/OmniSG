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
    pc_dir = Path(cfg.get("artifact_dir") or (Path(ctx.source_file).parent / (Path(ctx.source_file).stem + "_omnisg")))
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

    # Prefer a sibling OBJ's UV texture when available. ``auto`` keeps PLY/PCD
    # inputs working without making Open3D a hard dependency.
    faces = data.get("faces")
    render_faces = None
    if faces is not None:
        render_faces = pc.strip_ceiling_faces(data["points"], faces)
    requested_renderer = str(cfg.get("renderer", "auto")).lower()
    if requested_renderer not in {"auto", "legacy", "textured_uv"}:
        raise ValueError("pointcloud.renderer must be auto, legacy, or textured_uv")
    textured_mesh = None
    textured_error = None
    if render_faces is not None and requested_renderer in {"auto", "textured_uv"}:
        try:
            import open3d  # noqa: F401 -- verify optional backend before entering view loop

            from ..vision.textured_renderer import find_textured_obj, load_textured_mesh

            obj_path = find_textured_obj(ctx.source_file)
            if obj_path is None:
                raise ValueError("no sibling textured OBJ/MTL/diffuse texture found")
            textured_mesh = load_textured_mesh(str(obj_path))
            base_points = data["points"][:len(textured_mesh.vertices)]
            if (len(base_points) != len(textured_mesh.vertices)
                    or float(np.abs(base_points - textured_mesh.vertices).max()) > 1e-2):
                raise ValueError("PLY and textured OBJ vertex order does not match")
        except Exception as exc:
            textured_error = f"{type(exc).__name__}: {exc}"
            if requested_renderer == "textured_uv":
                raise RuntimeError(f"textured_uv renderer unavailable: {textured_error}") from exc
            ctx.state.setdefault("warnings", []).append(
                f"textured UV rendering unavailable; used legacy renderer ({textured_error})")
    camera_cfg = cfg.get("camera") or {}
    camera_mode = camera_cfg.get("mode", "orbit")
    specs = pc.make_views(
        data["points"], n_ring=n_ring, n_top=n_top,
        elevation_deg=58.0 if render_faces is not None else 50.0,
        camera_mode=camera_mode,
        eye_height=float(camera_cfg.get("eye_height", 3.0)),
        pitch_deg=float(camera_cfg.get("pitch_deg", -45.0)))
    global_cfg = cfg.get("global_discovery_view_selection") or {}
    global_method = global_cfg.get("method", "original")
    global_selected = global_method != "original"
    global_report = None
    if global_selected:
        if cfg.get("pipeline_mode") not in ("node_first", "direct"):
            raise ValueError("global discovery view selection requires pointcloud.pipeline_mode=node_first "
                             "(or direct, the GPT-direct baseline that reuses the same views)")
        if global_method not in ("visibility_aware", "quality_aware", "dual_round", "triple_round"):
            raise ValueError("global discovery method must be original, visibility_aware, quality_aware, dual_round or triple_round")
        # Selection only needs geometry (vertices + faces); UV/texture is not used by
        # the selector. A UV mesh keeps its own vertices; otherwise a plain triangle
        # mesh (e.g. a vertex-coloured PLY) is used through its first ``n_base``
        # points, which are exactly the mesh vertices the face indices refer to.
        if textured_mesh is not None:
            selection_vertices = textured_mesh.vertices
        elif faces is not None:
            selection_vertices = data["points"][:data.get("n_base", len(data["points"]))]
        else:
            raise ValueError(
                "global discovery selection requires a triangle mesh (UV-textured, or a plain mesh "
                "whose faces were kept; raise pointcloud.max_points above the vertex count). "
                "For a point cloud without faces use pointcloud.pipeline_mode: original "
                "(Triple-first in the web demo).")
        from ..vision.global_discovery_views import select_global_views, write_debug
        if global_method in ("dual_round", "triple_round"):
            from .pc_dual_discovery import dual_camera_specs
            specs, global_report, samples = dual_camera_specs(
                selection_vertices, faces, global_cfg, size, render_faces)
        else:
            specs, global_report, samples = select_global_views(
                selection_vertices, faces, global_cfg, width=size, height=size,
                visibility_faces=render_faces)
        ctx.state["global_discovery_view_report"] = global_report
        if bool(global_cfg.get("debug", False)):
            write_debug(pc_dir / "global_discovery_views", global_report, samples)
        if not specs:
            raise RuntimeError("global discovery found no safe view; see global_discovery_view_report")
        if global_report["status"] != "complete":
            ctx.state.setdefault("warnings", []).append(
                f"global discovery {global_method} selected only {len(specs)} valid views")
    import json
    (pc_dir / "camera_poses.json").write_text(json.dumps({
        "mode": global_method if global_selected else camera_mode, "views": [
            {"name": s["name"], "position": s["pos"].tolist(),
             "target": s["target"].tolist(),
             **({"discovery_role": s["discovery_role"]} if "discovery_role" in s else {})} for s in specs]}, indent=2))
    views = []
    for spec in specs:
        depth_map = face_map = None
        fov = float(spec.get("fov_deg", 60.0))
        spec_faces = render_faces
        if render_faces is not None and spec.get("keep_ceiling"):
            # Ceiling view: original faces (ceiling kept), optionally only the upper part
            # of the room so furniture below cannot occlude the ceiling.
            spec_faces = faces
        if spec_faces is not None and (spec.get("min_face_z") is not None
                                       or spec.get("max_face_z") is not None):
            # Height band of faces (ceiling_up: upper half; top_down: lower half).
            centroid_z = data["points"][spec_faces].mean(axis=1)[:, 2]
            keep = np.ones(len(spec_faces), bool)
            if spec.get("min_face_z") is not None:
                keep &= centroid_z >= float(spec["min_face_z"])
            if spec.get("max_face_z") is not None:
                keep &= centroid_z <= float(spec["max_face_z"])
            spec_faces = spec_faces[keep]
        if textured_mesh is not None:
            from ..vision.textured_renderer import render_textured_mesh_view

            rgb, index_map, depth_map, face_map = render_textured_mesh_view(
                textured_mesh, spec_faces, spec["pos"], spec["target"],
                width=size, height=size, fov_deg=fov)
        elif render_faces is not None:
            rgb, index_map = pc.render_mesh_view(
                data["points"], data["colors"], spec_faces,
                spec["pos"], spec["target"], width=size, height=size, fov_deg=fov)
        else:
            rgb, index_map = pc.render_view(
                data["points"], data["colors"], spec["pos"], spec["target"],
                width=size, height=size, fov_deg=fov)
        suffix = ".png" if textured_mesh is not None else ".jpg"
        path = pc_dir / f"view_{spec['name']}{suffix}"
        if suffix == ".png":
            Image.fromarray(rgb).save(path, compress_level=3)
        else:
            Image.fromarray(rgb).save(path, quality=90)
        if bool(cfg.get("save_render_maps", False)) and depth_map is not None:
            np.savez_compressed(pc_dir / f"view_{spec['name']}_render_maps.npz",
                                depth=depth_map, face_id=face_map,
                                point_index=index_map)
        coverage = float((index_map >= 0).mean())
        views.append({"name": spec["name"], "path": str(path),
                      "index_map": index_map, "coverage": coverage})
        if "discovery_role" in spec:
            views[-1]["discovery_role"] = spec["discovery_role"]
        if spec.get("view_context"):
            views[-1]["view_context"] = spec["view_context"]
        if global_selected:
            views[-1]["global_discovery_selected"] = True
            if bool(global_cfg.get("debug", False)):
                debug_name = spec["name"] if global_method in ("dual_round", "triple_round") else f"selected_{len(views)-1:02d}"
                Image.fromarray(rgb).save(pc_dir / "global_discovery_views" / f"{debug_name}.png")
    ctx.state["pc_node_first_auxiliary_views"] = [
        v for v in views if v.get("discovery_role") == "auxiliary"]
    # triple_round segments the auxiliary views too; dual_round keeps them as context only.
    ctx.state["views"] = (views if global_method == "triple_round" else
                          [v for v in views if v.get("discovery_role") != "auxiliary"])
    if textured_mesh is not None:
        mode_note, backend = "UV-textured mesh raycast, ceiling removed", "textured_uv"
    elif render_faces is not None:
        mode_note, backend = "legacy flat-color mesh, ceiling removed", "legacy_mesh"
    else:
        mode_note, backend = "legacy point splat", "legacy_point_splat"
    ctx.state["render_backend"] = backend
    ctx.state["_last_summary"] = (
        f"rendered {len(views)} virtual views ({mode_note}, {size}×{size}, "
        f"ring {n_ring} + top-down {n_top}, mean pixel coverage "
        f"{np.mean([v['coverage'] for v in views]):.0%})")
    ctx.state["_last_output"] = {
        "renderer": backend,
        "textured_fallback_error": textured_error,
        "views": [{"name": v["name"], "coverage": round(v["coverage"], 3)}
                  for v in views]}
    if global_selected:
        ctx.state["_last_summary"] = (
            f"rendered {len(views)} {global_method} global discovery views ({backend}, {size}x{size}); "
            f"area-sampled surface coverage {global_report['surface_coverage']:.1%}")
        ctx.state["_last_output"]["global_discovery_view_selection"] = {
            k: v for k, v in global_report.items()
            if k not in ("positions", "candidates", "selected")}
    return ctx
