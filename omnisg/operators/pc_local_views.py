"""Pure-mesh close-up discovery for the point-cloud Node-first route."""
from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..core.context import PipelineContext
from ..core.registry import register


DISCOVERY_SYSTEM = """You inspect four close-up virtual renders A, B, C, and D
of spatial regions of one 3D scene. Find visible, independently localizable
physical object instances missing from the supplied existing inventory. Panels
may overlap, so report the same physical object only once, where it is clearest.
Do not report surfaces, colors, shadows, holes, or render artifacts as objects.
Do not infer hidden objects and do not output relationships or boxes. Return
strict JSON only: {"new_nodes":[{"temp_id":"local_0001","panel_id":"A",
"name":"...","label":"...","referring_expression":"...","attributes":[],
"confidence":0.8,"reason_missed":"..."}]}. panel_id must be A, B, C, or D."""

def _settings(ctx: PipelineContext) -> dict:
    node_cfg = ((ctx.config.get("pointcloud") or {}).get("node_first") or {})
    return node_cfg.get("local_views") or {}


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def _confidence(value: Any, default: float = 0.5) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        result = default
    if not math.isfinite(result):
        result = default
    return max(0.0, min(1.0, result))


def _mosaic(panel_paths: dict[str, Path], output: Path) -> None:
    from PIL import Image, ImageDraw

    opened = {key: Image.open(path).convert("RGB") for key, path in panel_paths.items()}
    cell = max(max(image.size) for image in opened.values())
    gutter = max(12, cell // 64)
    canvas = Image.new("RGB", (2 * cell + 3 * gutter, 2 * cell + 3 * gutter),
                       (235, 235, 235))
    draw = ImageDraw.Draw(canvas)
    positions = {"A": (gutter, gutter), "B": (2 * gutter + cell, gutter),
                 "C": (gutter, 2 * gutter + cell),
                 "D": (2 * gutter + cell, 2 * gutter + cell)}
    colors = {"A": (220, 40, 40), "B": (40, 120, 230),
              "C": (30, 170, 80), "D": (180, 70, 200)}
    for panel_id, image in opened.items():
        from ..vision.vlm_images import fit_panel
        fitted = fit_panel(image, cell, cell)
        x, y = positions[panel_id]
        x += (cell - fitted.width) // 2
        y += (cell - fitted.height) // 2
        canvas.paste(fitted, (x, y))
        width = max(4, cell // 180)
        draw.rectangle((x, y, x + fitted.width - 1, y + fitted.height - 1),
                       outline=colors[panel_id], width=width)
        badge = max(42, cell // 12)
        draw.rectangle((x, y, x + badge, y + badge), fill=colors[panel_id])
        draw.text((x + badge // 3, y + badge // 6), panel_id, fill=(255, 255, 255))
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, compress_level=3)
    for image in opened.values():
        image.close()


def _call_json(client, system: str, prompt: str, image: Path,
               attempts: int, expected_key: str) -> tuple[dict | None, str | None, int]:
    response, error, calls = None, None, 0
    for _ in range(attempts):
        calls += 1
        try:
            value = client.chat_json(system, prompt, images=[str(image)])
            if isinstance(value.get(expected_key), list):
                response = value
                break
            error = f"response has no {expected_key} array"
        except Exception as exc:
            error = f"{type(exc).__name__}: {str(exc)[:500]}"
    return response, error, calls


@register("pc_node_first_local_views")
def pc_node_first_local_views(ctx: PipelineContext) -> PipelineContext:
    """Render four UV close-ups and discover concepts for full-image SAM3."""
    import numpy as np
    from PIL import Image

    cfg = _settings(ctx)
    if not bool(cfg.get("enabled", False)):
        ctx.state["_last_summary"] = "local UV discovery disabled"
        ctx.state["_last_output"] = {"enabled": False}
        return ctx
    results = ctx.state.get("pc_node_first_view_results")
    data = ctx.state.get("pc")
    if results is None or data is None:
        raise ValueError("pc_node_first_local_views requires global node results and pc")
    out_dir = Path(ctx.state["pc_dir"]) / "node_first" / "local_views"
    out_dir.mkdir(parents=True, exist_ok=True)
    fail_open = bool(cfg.get("fail_open", True))

    try:
        from ..llm import LLMClient, resolve_model
        from ..vision import pointcloud as pc
        from ..vision.local_mesh_views import render_local_view, spatial_quadrants
        from ..vision.textured_renderer import find_textured_obj, load_textured_mesh
        from .image_node_first import _allowed_object_labels

        faces = data.get("faces")
        if faces is None:
            raise ValueError("local UV views require triangle faces")
        obj_path = find_textured_obj(ctx.source_file)
        if obj_path is None:
            raise ValueError("local UV views require a sibling textured OBJ/MTL/texture")
        mesh = load_textured_mesh(str(obj_path))
        base_points = data["points"][:len(mesh.vertices)]
        if (len(base_points) != len(mesh.vertices) or
                float(np.abs(base_points - mesh.vertices).max()) > 1e-2):
            raise ValueError("PLY and textured OBJ vertex order does not match")
        render_faces = pc.strip_ceiling_faces(data["points"], faces)
        regions = spatial_quadrants(mesh.vertices, float(cfg.get("overlap", 0.15)))
        if len(regions) != 4:
            raise ValueError(f"expected four non-empty spatial regions, got {len(regions)}")

        size = max(256, int(cfg.get("render_size", 1024)))
        preview_size = max(128, int(cfg.get("preview_size", 320)))
        azimuths = tuple(float(v) for v in cfg.get(
            "candidate_azimuths", [0, 90, 180, 270]))
        if not azimuths:
            raise ValueError("candidate_azimuths must not be empty")
        metadata = {"source_policy": "mesh_geometry_and_uv_texture_only",
                    "source_obj": str(obj_path), "panels": []}
        panel_paths: dict[str, Path] = {}
        local_views = []

        def save_preview(panel_id, record, rgb, index_map, depth, face_map):
            azimuth = int(round(record["azimuth_deg"]))
            path = out_dir / "camera_previews" / f"panel_{panel_id}_az_{azimuth:03d}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgb).save(path, compress_level=3)
            if bool(cfg.get("save_preview_maps", False)):
                np.savez_compressed(path.with_suffix(".npz"), depth=depth,
                                    face_id=face_map, point_index=index_map)

        for region in regions:
            local = render_local_view(
                mesh, render_faces, region, size=size, preview_size=preview_size,
                candidate_azimuths=azimuths,
                elevation_deg=float(cfg.get("elevation_deg", 58.0)),
                fov_deg=float(cfg.get("fov_deg", 60.0)),
                target_fill=float(cfg.get("target_fill", 0.78)),
                preview_callback=save_preview)
            name = f"local_{local.panel_id}"
            image_path = out_dir / f"{name}.png"
            maps_path = out_dir / f"{name}_render_maps.npz"
            Image.fromarray(local.rgb).save(image_path, compress_level=3)
            # These maps make every accepted box and mask auditable in 3D.
            np.savez_compressed(maps_path, depth=local.depth,
                                face_id=local.face_map, point_index=local.index_map)
            panel_paths[local.panel_id] = image_path
            coverage = float((local.index_map >= 0).mean())
            local_views.append({"name": name, "path": str(image_path),
                                "index_map": local.index_map, "coverage": coverage,
                                "local_panel_id": local.panel_id})
            metadata["panels"].append({
                "panel_id": local.panel_id, "view": name, "path": str(image_path),
                "render_maps": str(maps_path), "coverage": coverage,
                "camera_position": local.camera_position.tolist(),
                "target": local.target.tolist(), "azimuth_deg": local.azimuth_deg,
                "bounds_min": local.bounds_min.tolist(),
                "bounds_max": local.bounds_max.tolist(),
                "candidate_scores": list(local.candidate_scores),
            })

        mosaic_path = out_dir / "local_2x2_mosaic.png"
        _mosaic(panel_paths, mosaic_path)
        _atomic_json(out_dir / "render_metadata.json", metadata)

        inventory = [{"label": node.get("label"),
                      "referring_expression": node.get("referring_expression"),
                      "source_view": row.get("view")}
                     for row in results for node in row.get("nodes", [])]
        image_settings = (ctx.config.get("image") or {}).get("node_first") or {}
        allowed = _allowed_object_labels(image_settings)
        discovery_data = {
            "task": "discover_missing_nodes", "panel_layout": [["A", "B"], ["C", "D"]],
            "existing_inventory": inventory,
            "inspection_focus": ["small objects", "partly occluded objects",
                                 "wall-mounted objects", "floor-level objects",
                                 "objects inside containers", "visible body parts",
                                 "clothing and worn accessories"],
        }
        if allowed:
            discovery_data["allowed_object_labels"] = allowed
        discovery_prompt = json.dumps(discovery_data, ensure_ascii=False, indent=2)
        entry = resolve_model(ctx.model, ctx.config.get("registry"))
        ctx.model = entry["name"]
        client = LLMClient(entry, timeout=float(cfg.get("timeout", 180)))
        attempts = max(1, int(cfg.get("retry_count", 1)) + 1)
        discovery, discovery_error, discovery_calls = _call_json(
            client, DISCOVERY_SYSTEM, discovery_prompt, mosaic_path, attempts, "new_nodes")
        _atomic_json(out_dir / "discovery.json", {
            "system_prompt": DISCOVERY_SYSTEM, "user_prompt": discovery_prompt,
            "model": entry.get("model_id", entry["name"]), "provider": entry.get("provider"),
            "model_calls": discovery_calls, "raw_response": discovery,
            "error": discovery_error,
        })
        if discovery is None:
            raise RuntimeError(f"local discovery failed: {discovery_error}")

        max_nodes = max(0, int(cfg.get("max_new_nodes", 24)))
        allowed_set = set(allowed)
        candidates, candidate_rejections, seen_ids = [], [], set()
        for index, item in enumerate(discovery.get("new_nodes", [])):
            if len(candidates) >= max_nodes:
                break
            if not isinstance(item, dict):
                continue
            panel_id = str(item.get("panel_id") or "").strip().upper()
            label = str(item.get("label") or "").strip().lower()
            if panel_id not in panel_paths or not label:
                candidate_rejections.append(
                    {"index": index, "reason": "invalid_panel_or_label", "item": item})
                continue
            if allowed_set and label not in allowed_set:
                candidate_rejections.append(
                    {"index": index, "reason": "label_outside_vocabulary", "item": item})
                continue
            temp_id = str(item.get("temp_id") or f"local_{index + 1:04d}").strip()
            if temp_id in seen_ids:
                temp_id = f"local_{index + 1:04d}"
            seen_ids.add(temp_id)
            candidates.append({
                "temp_id": temp_id, "panel_id": panel_id,
                "name": str(item.get("name") or temp_id).strip(), "label": label,
                "referring_expression": str(item.get("referring_expression") or label).strip(),
                "attributes": [str(v).strip() for v in item.get("attributes", [])
                               if str(v).strip()],
                "confidence": _confidence(item.get("confidence")),
                "reason_missed": str(item.get("reason_missed") or "local close-up").strip(),
            })

        nodes_by_panel: dict[str, list] = defaultdict(list)
        for candidate in candidates:
            panel_id = candidate["panel_id"]
            nodes_by_panel[panel_id].append({
                "id": candidate["temp_id"], "name": candidate["name"],
                "label": candidate["label"], "raw_label": candidate["label"],
                "attributes": candidate["attributes"],
                "referring_expression": candidate["referring_expression"],
                "confidence": candidate["confidence"],
                "grounding_confidence": None,
                "grounding": {"type": "sam3_full_image_concept",
                              "concept": candidate["label"]},
                "source": "pointcloud_local_uv_sam3_concept_search",
            })
        _atomic_json(out_dir / "sam3_concept_queries.json", {
            "panels": {panel_id: sorted({node["label"] for node in nodes})
                       for panel_id, nodes in nodes_by_panel.items()},
            "source_candidates": candidates,
        })

        local_results = []
        for view in local_views:
            panel_id = view["local_panel_id"]
            if nodes_by_panel[panel_id]:
                local_results.append({
                    "view": view["name"], "path": view["path"],
                    "coverage": view["coverage"], "nodes": nodes_by_panel[panel_id],
                    "run_dir": str(out_dir), "model": ctx.model, "error": None,
                    "source": "local_uv_mosaic",
                })
        ctx.state["views"].extend(local_views)
        results.extend(local_results)
        ctx.state["pc_node_first_local_views"] = local_views
        ctx.state["pc_node_first_local_results"] = local_results
        _atomic_json(out_dir / "validated_nodes.json", {
            "candidates": candidates, "candidate_rejections": candidate_rejections,
            "sam3_queries": {panel: sorted({node["label"] for node in nodes})
                             for panel, nodes in nodes_by_panel.items()},
        })
        global_dir = Path(ctx.state["pc_dir"]) / "node_first"
        _atomic_json(global_dir / "view_nodes.json", {
            "views": [{k: v for k, v in row.items() if k != "model"} for row in results]
        })
        total_calls = discovery_calls
        ctx.state["pc_node_first_local_model_calls"] = total_calls
        ctx.state["_last_summary"] = (
            f"local UV discovery: 4 close-up views, {len(candidates)} candidates, "
            f"{len(candidates)} concept additions, {total_calls} VLM calls")
        ctx.state["_last_output"] = {
            "enabled": True, "views": 4, "candidates": len(candidates),
            "concept_additions": len(candidates), "model_calls": total_calls,
            "mosaic": str(mosaic_path), "artifact_dir": str(out_dir),
        }
        return ctx
    except Exception as exc:
        error = f"{type(exc).__name__}: {str(exc)[:1000]}"
        _atomic_json(out_dir / "error.json", {"error": error, "fail_open": fail_open})
        if not fail_open:
            raise
        ctx.state.setdefault("warnings", []).append(
            f"local UV supplemental discovery skipped ({error})")
        ctx.state["_last_summary"] = f"local UV supplemental discovery skipped: {error}"
        ctx.state["_last_output"] = {"enabled": True, "skipped": True, "error": error}
        return ctx
