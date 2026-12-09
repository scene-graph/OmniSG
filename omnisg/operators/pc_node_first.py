"""Point-cloud node-first operators.

This is an independent alternative to ``pc_instance_seg -> pc_label``.  It
runs image node discovery on selected virtual views, searches every discovered
concept with full-view SAM3, back-projects all valid masks through each view's
pixel-to-point ``index_map``, and reconciles the observations in 3D.
The original point-cloud operators are deliberately left unchanged.
"""
from __future__ import annotations

import copy
import json
import math
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..core.context import PipelineContext
from ..core.registry import register


_IMAGE_NODE_STEPS = [
    {"id": "node_discovery", "op": "node_first_discovery"},
]

_STRUCTURAL = {"floor", "wall", "ceiling"}

_MERGE_SYSTEM = """\
You compare candidate object observations from different rendered views of the
same 3D scene. Decide whether each pair shows the SAME PHYSICAL OBJECT.
The views can have very different camera angles. Use the highlighted crops and
the supplied 3D overlap evidence. Objects of the same class can still be
different instances. Return JSON only:
{"decisions":[{"pair_id":"...","action":"merge|keep_separate","confidence":0.0}]}
Return one decision for every pair_id. Be conservative: use keep_separate when
the evidence does not clearly establish one physical object."""


def _settings(ctx: PipelineContext) -> dict:
    return (ctx.config.get("pointcloud") or {}).get("node_first") or {}


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
                   encoding="utf-8")
    os.replace(tmp, path)


def _ring_index(view: dict) -> int:
    try:
        return int(str(view["name"]).rsplit("_", 1)[1])
    except (ValueError, IndexError):
        return 0


def _select_views(views: list[dict], cfg: dict) -> list[dict]:
    """Choose evenly spaced ring views plus the best top view."""
    global_selected = [v for v in views if v.get("global_discovery_selected")]
    if global_selected:
        return global_selected
    view_cfg = cfg.get("views") or {}
    rings = sorted((v for v in views if str(v["name"]).startswith("ring_")),
                   key=_ring_index)
    tops = sorted((v for v in views if str(v["name"]).startswith("top_")),
                  key=lambda v: -float(v.get("coverage", 0)))
    count = min(max(0, int(view_cfg.get("primary_ring_views", 3))), len(rings))
    selected: list[dict] = []
    if count:
        indices = list(dict.fromkeys(
            min(len(rings) - 1, round(i * len(rings) / count)) for i in range(count)
        ))
        selected.extend(rings[i] for i in indices)
    if bool(view_cfg.get("include_top_view", True)) and tops:
        selected.append(tops[0])
    if not selected:
        selected = sorted(views, key=lambda v: -float(v.get("coverage", 0)))[:1]
    max_views = max(1, int(view_cfg.get("max_views", 6)))
    return selected[:max_views]


def _confidence(value: Any, default: float = 0.5) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        result = default
    if not math.isfinite(result):
        result = default
    return max(0.0, min(1.0, result))


def _nodes_from_discovery(candidates: list[dict], source: str) -> list[dict]:
    nodes = []
    for candidate in candidates:
        temp_id = str(candidate["temp_id"])
        label = str(candidate.get("raw_label") or "object").strip().lower()
        nodes.append({
            "id": temp_id, "name": candidate.get("name") or temp_id,
            "label": label,
            "raw_label": candidate.get("raw_label"),
            "attributes": list(candidate.get("attributes") or []),
            "referring_expression": candidate.get("referring_expression"),
            "confidence": _confidence(candidate.get("discovery_confidence")),
            "grounding_confidence": None,
            "grounding": {"type": "sam3_full_image_concept", "concept": label},
            "source": source,
        })
    return nodes


@register("pc_node_first_views")
def pc_node_first_views(ctx: PipelineContext) -> PipelineContext:
    """Discover concepts; SAM3 performs all spatial search in the next stage."""
    from ..core import runner

    if ((ctx.config.get("pointcloud") or {}).get(
            "global_discovery_view_selection") or {}).get("method") in ("dual_round", "triple_round"):
        from .pc_dual_discovery import run_dual_discovery
        return run_dual_discovery(ctx)

    views = ctx.state.get("views")
    if not views:
        raise ValueError("pc_node_first_views requires rendered views")
    cfg = _settings(ctx)
    selected = _select_views(views, cfg)
    out_dir = Path(ctx.state["pc_dir"]) / "node_first"
    view_root = out_dir / "views"
    view_root.mkdir(parents=True, exist_ok=True)

    def process(view: dict) -> dict:
        child_config = copy.deepcopy(ctx.config)
        image_cfg = child_config.setdefault("image", {})
        image_cfg["pipeline_mode"] = "node_first_pairwise"
        node_cfg = image_cfg.setdefault("node_first", {})
        run_dir = view_root / str(view["name"])
        node_cfg["run_dir"] = str(run_dir)
        if view.get("view_context"):
            node_cfg["view_context"] = view["view_context"]
        child = PipelineContext(
            modality="image", source_file=str(view["path"]), model=ctx.model,
            config=child_config,
        )
        try:
            child = runner.run(child, copy.deepcopy(_IMAGE_NODE_STEPS))
            candidates = child.state.get("node_candidates") or []
            nodes = _nodes_from_discovery(
                candidates, "pointcloud_global_sam3_concept_search")
            _atomic_json(run_dir / "sam3_concept_queries.json", {
                "queries": sorted({node["label"] for node in nodes}),
                "source_candidates": candidates,
            })
            summary_path = run_dir / "node_discovery_summary.json"
            call_count = 1
            if "resumed cached" in child.state.get("_last_summary", ""):
                call_count = 0
            elif summary_path.exists():
                call_count = int(json.loads(summary_path.read_text()).get("model_api_call_count", 1))
            return {
                "model_calls": call_count,
                "view": view["name"], "path": view["path"],
                "coverage": float(view.get("coverage", 0)), "nodes": nodes,
                "run_dir": str(run_dir), "model": child.model, "error": None,
                "sam3_concepts": len({node["label"] for node in nodes}),
            }
        except Exception as exc:
            return {
                "view": view["name"], "path": view["path"],
                "coverage": float(view.get("coverage", 0)), "nodes": [],
                "run_dir": str(run_dir), "model": ctx.model,
                "error": f"{type(exc).__name__}: {str(exc)[:500]}",
                "sam3_concepts": 0,
            }

    requested_workers = int((cfg.get("views") or {}).get("max_workers", 2))
    workers = max(1, min(requested_workers, len(selected)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(process, selected))
    successful = [row for row in results if row["error"] is None]
    if not successful:
        errors = "; ".join(row["error"] or "unknown" for row in results)
        raise RuntimeError(f"node-first failed on every selected point-cloud view: {errors}")
    ctx.model = successful[0]["model"]
    ctx.state["pc_node_first_view_results"] = results
    ctx.state["pc_node_first_selected_views"] = [row["view"] for row in results]
    serializable = [{k: v for k, v in row.items() if k != "model"} for row in results]
    _atomic_json(out_dir / "view_nodes.json", {"views": serializable})
    total = sum(len(row["nodes"]) for row in successful)
    failures = len(results) - len(successful)
    model_calls = len(successful)
    ctx.state["pc_node_first_view_model_calls"] = model_calls
    ctx.state["_last_summary"] = (
        f"pointcloud node-first: {total} discovered node observations "
        f"from {len(successful)}/{len(results)} selected views; {model_calls} VLM calls; "
        f"{workers} view workers"
    )
    ctx.state["_last_output"] = {
        "selected_views": [row["view"] for row in results],
        "successful_views": len(successful), "failed_views": failures,
        "node_observations": total, "model_calls": model_calls,
    }
    return ctx


def _expand_box(box: tuple[int, int, int, int], width: int, height: int,
                margin: float) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    px, py = int(round((x1 - x0) * margin)), int(round((y1 - y0) * margin))
    return max(0, x0 - px), max(0, y0 - py), min(width, x1 + px), min(height, y1 + py)


def _split_candidate(point_idx, label: str, data: dict, cfg: dict) -> list:
    import numpy as np

    bp_cfg = cfg.get("backprojection") or {}
    if (not bool(bp_cfg.get("split_disconnected_components", True)) or
            label.casefold() in _STRUCTURAL):
        return [point_idx]
    scene_diag = float(np.linalg.norm(data["points"].max(0) - data["points"].min(0)))
    configured_eps = bp_cfg.get("cluster_eps")
    eps = float(configured_eps) if configured_eps is not None else max(0.04, scene_diag * 0.012)
    min_samples = max(1, int(bp_cfg.get("cluster_min_points", 1)))
    min_component = max(1, int(bp_cfg.get("min_component_points", 1)))
    if len(point_idx) < 2 * min_component:
        return [point_idx]
    from ..vision import pointcloud as pc

    labels = pc.cluster_dbscan(data["points"][point_idx], eps=eps,
                               min_points=min_samples)
    parts = [point_idx[labels == lab] for lab in np.unique(labels) if lab >= 0]
    parts = [part for part in parts if len(part) >= min_component]
    # Avoid turning an imperfect sparse render into many fragments. Split only
    # when at least two substantial components explain most observed points.
    if len(parts) >= 2 and sum(map(len, parts)) >= 0.70 * len(point_idx):
        return parts
    return [point_idx]


def _full_mask_quality(instance: dict, width: int, height: int,
                       cfg: dict) -> tuple[dict | None, str | None]:
    import numpy as np

    mask = np.asarray(instance.get("mask"), dtype=bool)
    if mask.shape != (height, width):
        return None, "mask_shape_mismatch"
    if not mask.any():
        return None, "empty_mask"
    area_ratio = float(mask.sum()) / float(width * height)
    if area_ratio < float(cfg.get("min_mask_area_ratio", 0.0)):
        return None, "mask_too_small"
    if area_ratio > float(cfg.get("max_mask_area_ratio", 0.85)):
        return None, "mask_too_large"
    score = _confidence(instance.get("score"), 0.0)
    return {"mask": mask, "mask_score": score, "area_ratio": area_ratio}, None


def _concept_slug(label: str) -> str:
    slug = "".join(character if character.isalnum() else "_" for character in label)
    return slug.strip("_") or "object"


@register("pc_node_first_masks")
def pc_node_first_masks(ctx: PipelineContext) -> PipelineContext:
    """Search each discovered concept over the full view and back-project every mask."""
    import numpy as np
    from PIL import Image

    from ..vision import pointcloud as pc
    from ..vision import sam3_backend

    results = ctx.state.get("pc_node_first_view_results")
    views = ctx.state.get("views")
    data = ctx.state.get("pc")
    if results is None or not views or data is None:
        raise ValueError("pc_node_first_masks requires view node results, views, and pc")
    cfg = _settings(ctx)
    sam_cfg = cfg.get("sam3") or {}
    global_sam_cfg = ctx.config.get("sam3") or {}
    if not bool(sam_cfg.get("enabled", True)):
        raise ValueError("point-cloud full-image concept search requires SAM3")
    min_points = max(1, int(sam_cfg.get("min_points", 1)))
    max_instances = max(1, int(sam_cfg.get("max_instances_per_concept", 12)))
    out_dir = Path(ctx.state["pc_dir"]) / "node_first"
    mask_dir = out_dir / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    by_view = {str(view["name"]): view for view in views}
    candidates, diagnostics = [], []
    sam_errors = concept_queries = raw_masks = accepted_masks = 0

    for row in results:
        if row.get("error"):
            continue
        view = by_view.get(str(row["view"]))
        nodes = row.get("nodes", [])
        if view is None or not nodes:
            continue
        with Image.open(view["path"]) as source:
            width, height = source.size
        nodes_by_label: dict[str, list[dict]] = defaultdict(list)
        for node in nodes:
            label = str(node.get("raw_label") or node.get("label") or "object").strip().lower()
            nodes_by_label[label].append(node)

        for concept_index, (label, label_nodes) in enumerate(sorted(nodes_by_label.items())):
            concept_queries += 1
            error = None
            try:
                instances = sam3_backend.segment_concept(
                    str(view["path"]), label,
                    score_threshold=float(sam_cfg.get("score_threshold", 0.35)),
                    device=global_sam_cfg.get("device", "auto"),
                    checkpoint_dir=global_sam_cfg.get("checkpoint_dir"),
                )
            except Exception as exc:
                sam_errors += 1
                instances = []
                error = f"{type(exc).__name__}: {str(exc)[:300]}"
            raw_masks += len(instances)
            if not instances:
                diagnostics.append({
                    "view": row["view"], "concept": label,
                    "source_node_ids": [node["id"] for node in label_nodes],
                    "status": "rejected", "reason": "sam3_returned_no_masks",
                    "sam3_error": error,
                })
                continue
            if len(instances) > max_instances:
                diagnostics.append({
                    "view": row["view"], "concept": label, "status": "limited",
                    "reason": "max_instances_per_concept",
                    "raw_masks": len(instances), "kept_for_validation": max_instances,
                })
            hints = sorted(label_nodes, key=lambda node: -float(node.get("confidence", 0.5)))
            for mask_index, instance in enumerate(instances[:max_instances]):
                quality, reason = _full_mask_quality(instance, width, height, sam_cfg)
                mask_id = f"q{concept_index:03d}_{_concept_slug(label)}_{mask_index:03d}"
                if quality is None:
                    diagnostics.append({
                        "view": row["view"], "concept": label, "mask_index": mask_index,
                        "status": "rejected", "reason": reason,
                    })
                    continue
                mask = quality["mask"]
                point_idx = pc.backproject_mask(mask, view["index_map"])
                if len(point_idx) < min_points:
                    diagnostics.append({
                        "view": row["view"], "concept": label, "mask_index": mask_index,
                        "status": "rejected", "reason": "too_few_points",
                        "points": int(len(point_idx)),
                    })
                    continue
                hint = hints[mask_index % len(hints)]
                ys, xs = np.nonzero(mask)
                box = [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)]
                mask_path = mask_dir / f"{row['view']}__{mask_id}.png"
                Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
                parts = _split_candidate(point_idx, label, data, cfg)
                accepted_masks += 1
                for part_index, part in enumerate(parts):
                    candidate_id = f"{row['view']}__{mask_id}__c{part_index}"
                    candidates.append({
                        "candidate_id": candidate_id, "view": row["view"],
                        "view_path": str(view["path"]), "local_node_id": hint["id"],
                        "source_node_ids": [node["id"] for node in label_nodes],
                        "label": label, "raw_label": hint.get("raw_label") or label,
                        "attributes": (list(hint.get("attributes") or [])
                                       if len(hints) == 1 else []),
                        "referring_expression": f"SAM3 full-image {label} instance {mask_index + 1}",
                        "node_confidence": max(float(node.get("confidence", 0.5))
                                               for node in hints),
                        "grounding_confidence": quality["mask_score"],
                        "bbox_xyxy": box, "crop_path": str(view["path"]),
                        "mask_path": str(mask_path),
                        "mask_source": "sam3_full_image_concept",
                        "mask_score": quality["mask_score"],
                        "mask_area_ratio": quality["area_ratio"],
                        "sam3_mask_index": mask_index,
                        "point_idx": np.asarray(part, dtype=np.int64),
                    })
                diagnostics.append({
                    "view": row["view"], "concept": label, "mask_index": mask_index,
                    "status": "accepted", "mask_source": "sam3_full_image_concept",
                    "mask_score": round(quality["mask_score"], 4),
                    "mask_area_ratio": round(quality["area_ratio"], 6),
                    "points": int(len(point_idx)), "components": len(parts),
                })

    if not candidates:
        raise RuntimeError("point-cloud node-first produced no full-image SAM3 candidates")
    ctx.state["pc_node_first_candidates"] = candidates
    np.savez_compressed(out_dir / "backprojected_candidates.npz",
                        **{candidate["candidate_id"]: candidate["point_idx"].astype(np.uint32)
                           for candidate in candidates})
    serializable = [{key: value for key, value in candidate.items() if key != "point_idx"}
                    | {"point_count": int(len(candidate["point_idx"]))}
                    for candidate in candidates]
    _atomic_json(out_dir / "backprojected_candidates.json", {
        "candidates": serializable, "diagnostics": diagnostics,
        "selection_mode": "full_image_all_masks", "bbox_fallback_count": 0,
    })
    rejected = sum(record.get("status") == "rejected" for record in diagnostics)
    ctx.state["pc_node_first_mask_model_calls"] = 0
    ctx.state["_last_summary"] = (
        f"node-first full-image SAM3: {concept_queries} concept queries, "
        f"{raw_masks} raw masks -> {accepted_masks} accepted masks -> "
        f"{len(candidates)} 3D candidates; {rejected} rejected; {sam_errors} SAM3 errors"
    )
    ctx.state["_last_output"] = {
        "concept_queries": concept_queries, "raw_mask_count": raw_masks,
        "accepted_mask_count": accepted_masks, "candidate_count": len(candidates),
        "rejected_count": rejected, "bbox_fallback_count": 0,
        "sam3_error_count": sam_errors,
    }
    return ctx
def _candidate_geometry(candidate: dict, points):
    import numpy as np

    pts = points[candidate["point_idx"]]
    mn, mx = pts.min(0), pts.max(0)
    return mn, mx, pts.mean(0)


def _bbox3d_iou(a_min, a_max, b_min, b_max) -> float:
    import numpy as np

    inter_size = np.maximum(0.0, np.minimum(a_max, b_max) - np.maximum(a_min, b_min))
    inter = float(np.prod(inter_size))
    va = float(np.prod(np.maximum(0.0, a_max - a_min)))
    vb = float(np.prod(np.maximum(0.0, b_max - b_min)))
    union = va + vb - inter
    return inter / union if union > 0 else 0.0


def _pair_metrics(a: dict, b: dict, points, scene_diag: float) -> dict:
    import numpy as np

    inter = np.intersect1d(a["point_idx"], b["point_idx"], assume_unique=True)
    union_size = len(a["point_idx"]) + len(b["point_idx"]) - len(inter)
    amn, amx, ac = _candidate_geometry(a, points)
    bmn, bmx, bc = _candidate_geometry(b, points)
    return {
        "point_overlap": len(inter) / min(len(a["point_idx"]), len(b["point_idx"])),
        "point_iou": len(inter) / union_size if union_size else 0.0,
        "bbox3d_iou": _bbox3d_iou(amn, amx, bmn, bmx),
        "normalized_center_distance": float(np.linalg.norm(ac - bc)) / max(scene_diag, 1e-6),
        "label_match": a["label"].casefold() == b["label"].casefold(),
    }


def _core_compatible(metrics: dict, same_label: bool, cfg: dict) -> bool:
    """Require every fused observation to match the group's strongest member."""
    if same_label:
        return (
            metrics["point_iou"] >= float(cfg.get("core_point_iou_threshold", 0.05)) or
            metrics["point_overlap"] >= float(cfg.get("core_point_overlap_threshold", 0.20))
        )
    return (
        metrics["point_iou"] >= float(cfg.get("core_cross_label_point_iou", 0.25)) and
        metrics["point_overlap"] >= float(cfg.get("core_cross_label_overlap", 0.60))
    )


def _crop_for_panel(candidate: dict, margin: float, with_mask: bool = False):
    from PIL import Image, ImageDraw

    image = Image.open(candidate["view_path"]).convert("RGB")
    box = tuple(map(int, candidate["bbox_xyxy"]))
    crop_box = _expand_box(box, image.width, image.height, margin)
    crop = image.crop(crop_box)
    if with_mask:
        import numpy as np
        mask_path = candidate.get("mask_path")
        if not mask_path:
            raise ValueError("fusion verification requires the saved SAM3 mask")
        with Image.open(mask_path) as source_mask:
            if source_mask.size != image.size:
                raise ValueError("fusion verification mask and source image sizes differ")
            mask = source_mask.convert("L").crop(crop_box)
        alpha = Image.fromarray((np.asarray(mask) > 0).astype(np.uint8) * 100)
        overlay = Image.new("RGB", crop.size, (0, 220, 255))
        crop = Image.composite(overlay, crop, alpha)
    draw = ImageDraw.Draw(crop)
    local = (box[0] - crop_box[0], box[1] - crop_box[1],
             box[2] - crop_box[0], box[3] - crop_box[1])
    line_width = max(1, min(4, round(min(box[2] - box[0], box[3] - box[1]) * 0.025)))
    draw.rectangle(local, outline=(255, 32, 32), width=line_width)
    return crop


def _verification_sheet(pairs: list[dict], path: Path, margin: float) -> None:
    from PIL import Image, ImageDraw

    panel_width, cell_height = 2000, 330
    sheet = Image.new("RGB", (panel_width, cell_height * len(pairs)), "white")
    draw = ImageDraw.Draw(sheet)
    for row_index, pair in enumerate(pairs):
        y0 = row_index * cell_height
        crops = [
            _crop_for_panel(candidate, margin, with_mask=with_mask)
            for candidate in (pair["a"], pair["b"])
            for with_mask in (False, True)]
        titles = ("A: bbox", "A: bbox + SAM3 mask",
                  "B: bbox", "B: bbox + SAM3 mask")
        for col, crop in enumerate(crops):
            candidate = pair["a"] if col < 2 else pair["b"]
            title = f"{titles[col]} | {candidate['view']} | {candidate['label']}"
            draw.text((10 + col * 500, y0 + 25), title, fill=(0, 0, 0))
            # thumbnail() never enlarges tiny object crops. Fit both large and
            # small crops into the same panel without drawing over the object.
            from ..vision.vlm_images import fit_panel
            crop = fit_panel(crop, 480, 280)
            x = 10 + col * 500 + (480 - crop.width) // 2
            y = y0 + 40 + (280 - crop.height) // 2
            sheet.paste(crop, (x, y))
        draw.text((10, y0 + 8), pair["pair_id"], fill=(0, 0, 0))
        draw.line((1000, y0 + 30, 1000, y0 + cell_height), fill=(80, 80, 80), width=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=92)


def _verify_ambiguous(ctx: PipelineContext, pairs: list[dict], cfg: dict,
                      out_dir: Path) -> tuple[list[dict], int]:
    if not pairs or not bool(cfg.get("verify_ambiguous", True)):
        return [], 0
    from ..llm import LLMClient, resolve_model

    entry = resolve_model(ctx.model, ctx.config.get("registry"))
    if entry.get("provider") == "mock":
        return [{"pair_id": p["pair_id"], "action": "keep_separate",
                 "confidence": 1.0, "reason": "mock_provider"} for p in pairs], 0
    client = LLMClient(entry)
    batch_size = max(1, int(cfg.get("panels_per_call", 4)))
    retries = max(1, int(cfg.get("retry_count", 1)) + 1)
    margin = float(cfg.get("crop_margin", 0.20))
    results, calls = [], 0
    for batch_index in range(0, len(pairs), batch_size):
        batch = pairs[batch_index:batch_index + batch_size]
        sheet = out_dir / "fusion_verification" / f"batch_{batch_index // batch_size:04d}.jpg"
        _verification_sheet(batch, sheet, margin)
        evidence = [{"pair_id": p["pair_id"], "candidate_a": p["a"]["label"],
                     "candidate_b": p["b"]["label"], **p["metrics"]} for p in batch]
        prompt = ("Decide each pair. Each row has four panels, from left to right: "
                  "candidate_a bbox only, candidate_a bbox with cyan SAM3 mask, "
                  "candidate_b bbox only, candidate_b bbox with cyan SAM3 mask. "
                  "The mask is the source SAM3 mask; multiple 3D fragments can share "
                  "one source mask. 3D evidence:\n" +
                  json.dumps(evidence, ensure_ascii=False, indent=2))
        parsed, error = None, None
        for _ in range(retries):
            calls += 1
            try:
                parsed = client.chat_json(_MERGE_SYSTEM, prompt, images=[str(sheet)])
                if isinstance(parsed.get("decisions"), list):
                    break
                parsed = None
            except Exception as exc:
                error = f"{type(exc).__name__}: {str(exc)[:300]}"
        by_id = {}
        if parsed:
            for row in parsed["decisions"]:
                if isinstance(row, dict):
                    by_id[str(row.get("pair_id") or "")] = row
        for pair in batch:
            row = by_id.get(pair["pair_id"], {})
            action = str(row.get("action") or "keep_separate")
            confidence = float(row.get("confidence", 0.0))
            if action not in {"merge", "keep_separate"} or not 0 <= confidence <= 1:
                action, confidence = "keep_separate", 0.0
            results.append({"pair_id": pair["pair_id"], "action": action,
                            "confidence": confidence, "error": error,
                            "sheet": str(sheet)})
    return results, calls


class _DisjointSet:
    def __init__(self, size: int):
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


@register("pc_node_first_fusion")
def pc_node_first_fusion(ctx: PipelineContext) -> PipelineContext:
    """Fuse cross-view 3D observations and emit the standard instance state."""
    import numpy as np

    candidates = ctx.state.get("pc_node_first_candidates")
    data = ctx.state.get("pc")
    if not candidates or data is None:
        raise ValueError("pc_node_first_fusion requires 3D candidates and pc")
    cfg = (_settings(ctx).get("fusion") or {})
    points = data["points"]
    scene_diag = float(np.linalg.norm(points.max(0) - points.min(0)))
    point_threshold = float(cfg.get("point_overlap_threshold", 0.25))
    bbox_threshold = float(cfg.get("bbox3d_iou_threshold", 0.20))
    center_threshold = float(cfg.get("max_normalized_center_distance", 0.15))
    ambiguity_point = float(cfg.get("ambiguity_point_overlap", 0.60))
    ambiguity_bbox = float(cfg.get("ambiguity_bbox3d_iou", 0.40))
    ambiguity_center = float(cfg.get("ambiguity_max_normalized_center_distance", 0.05))
    dsu = _DisjointSet(len(candidates))
    pair_records, ambiguous = [], []

    for i, a in enumerate(candidates):
        for j in range(i + 1, len(candidates)):
            b = candidates[j]
            if a["view"] == b["view"]:
                continue
            metrics = _pair_metrics(a, b, points, scene_diag)
            # Cross-label observations always require visual verification. A
            # large containment score alone is unsafe when a broad wall/bed
            # mask contains a small object mask.
            auto_merge = metrics["label_match"] and (
                metrics["point_overlap"] >= point_threshold or (
                    metrics["label_match"] and
                    metrics["bbox3d_iou"] >= bbox_threshold and
                    metrics["normalized_center_distance"] <= center_threshold
                )
            )
            is_ambiguous = (not auto_merge and
                            metrics["normalized_center_distance"] <= ambiguity_center and
                            (metrics["point_overlap"] >= ambiguity_point or
                             metrics["bbox3d_iou"] >= ambiguity_bbox))
            pair_id = f"p{i:04d}_{j:04d}"
            action = "merge" if auto_merge else "verify" if is_ambiguous else "separate"
            record = {"pair_id": pair_id, "a_index": i, "b_index": j,
                      "candidate_a": a["candidate_id"],
                      "candidate_b": b["candidate_id"], "metrics": metrics,
                      "rule_action": action}
            pair_records.append(record)
            if auto_merge:
                dsu.union(i, j)
            elif is_ambiguous:
                ambiguous.append({"pair_id": pair_id, "a_index": i, "b_index": j,
                                  "a": a, "b": b, "metrics": metrics})

    out_dir = Path(ctx.state["pc_dir"]) / "node_first"
    verified, model_calls = _verify_ambiguous(ctx, ambiguous, cfg, out_dir)
    verified_by_id = {row["pair_id"]: row for row in verified}
    apply_threshold = float(cfg.get("apply_confidence_threshold", 0.75))
    # How the core-compatibility check treats members joined by an applied VLM
    # merge: strict = unchanged cross-label thresholds (default), relaxed = use
    # the same-label thresholds, exempt = skip the check.
    vlm_core_mode = str(cfg.get("vlm_merge_core_check", "strict"))
    if vlm_core_mode not in ("strict", "relaxed", "exempt"):
        raise ValueError("fusion.vlm_merge_core_check must be strict, relaxed or exempt")
    vlm_links: dict[int, set[int]] = defaultdict(set)
    for pair in ambiguous:
        decision = verified_by_id.get(pair["pair_id"], {})
        if (decision.get("action") == "merge" and
                float(decision.get("confidence", 0)) >= apply_threshold):
            dsu.union(pair["a_index"], pair["b_index"])
            vlm_links[pair["a_index"]].add(pair["b_index"])
            vlm_links[pair["b_index"]].add(pair["a_index"])

    raw_groups: dict[int, list[int]] = defaultdict(list)
    for index in range(len(candidates)):
        raw_groups[dsu.find(index)].append(index)
    groups: list[list[int]] = []
    chain_rejections = []
    max_size_weight = float(cfg.get("max_size_weight", 12.0))
    # fusion.core_check=false keeps every union-find component whole (no
    # protection against chained merges); default true.
    core_check = bool(cfg.get("core_check", True))
    for member_indices in raw_groups.values():
        if not core_check:
            groups.append(list(member_indices))
            continue
        core = max(member_indices, key=lambda i: (
            candidates[i]["node_confidence"] * max(candidates[i]["mask_score"], 0.01) *
            min(math.sqrt(len(candidates[i]["point_idx"])), max_size_weight)
        ))
        accepted = [core]
        group_set = set(member_indices)
        for index in member_indices:
            if index == core:
                continue
            metrics = _pair_metrics(candidates[core], candidates[index], points, scene_diag)
            same_label = candidates[core]["label"].casefold() == candidates[index]["label"].casefold()
            vlm_linked = vlm_core_mode != "strict" and bool(vlm_links[index] & group_set)
            if vlm_linked and vlm_core_mode == "exempt":
                accepted.append(index)
            elif _core_compatible(metrics, same_label or vlm_linked, cfg):
                accepted.append(index)
            else:
                groups.append([index])
                chain_rejections.append({
                    "core": candidates[core]["candidate_id"],
                    "rejected": candidates[index]["candidate_id"], "metrics": metrics,
                })
        groups.append(accepted)
    provisional = []
    for member_indices in groups:
        members = [candidates[i] for i in member_indices]
        point_idx = np.unique(np.concatenate([m["point_idx"] for m in members]))
        weights = [max(1e-6, m["node_confidence"] * max(m["mask_score"], 0.25) *
                       min(math.sqrt(len(m["point_idx"])), max_size_weight)) for m in members]
        label_weights: dict[str, float] = defaultdict(float)
        for member, weight in zip(members, weights):
            label_weights[member["label"]] += weight
        label = max(label_weights, key=label_weights.get)
        chosen = max((pair for pair in zip(members, weights)
                      if pair[0]["label"] == label), key=lambda pair: pair[1])[0]
        attributes = list(dict.fromkeys(
            attr for member in members for attr in member.get("attributes", []) if attr
        ))
        quality = [m["node_confidence"] * max(m["mask_score"], 0.25) for m in members]
        confidence = float(np.average(quality, weights=weights))
        provisional.append({
            "point_idx": point_idx, "hint": label, "label": label,
            "raw_label": chosen.get("raw_label") or label,
            "attributes": attributes, "confidence": max(0.0, min(1.0, confidence)),
            "votes": len(members),
            "observations": [m["candidate_id"] for m in members],
            "mask_sources": sorted(set(m["mask_source"] for m in members)),
        })

    # One point can only belong to one final node. Prefer a confident compact
    # instance over a broad mask when two masks claim the same surface point.
    owner = np.full(len(points), -1, dtype=np.int32)
    priority = sorted(range(len(provisional)), key=lambda i: (
        -provisional[i]["confidence"], len(provisional[i]["point_idx"]),
    ))
    kept = []
    min_points = max(1, int((_settings(ctx).get("sam3") or {}).get("min_points", 1)))
    # An instance whose points were almost all claimed by higher-priority instances is a
    # duplicate observation of those objects; its scattered leftovers (often no triangle)
    # are dropped. Defaults (1 point, fraction 0) keep every non-empty remainder.
    min_kept = max(min_points, int(cfg.get("min_kept_points", 1)))
    min_kept_fraction = float(cfg.get("min_kept_fraction", 0.0))
    # Only instances with at most this many observations can be dropped (null = all):
    # multi-view instances are real objects even when an over-merged neighbour took
    # most of their points.
    min_kept_max_votes = cfg.get("min_kept_max_votes")
    dropped_after_assignment = []
    for old_index in priority:
        inst = provisional[old_index]
        available = inst["point_idx"][owner[inst["point_idx"]] < 0]
        droppable = min_kept_max_votes is None or inst["votes"] <= int(min_kept_max_votes)
        if len(available) < min_points or (droppable and (
                len(available) < min_kept or
                len(available) < min_kept_fraction * len(inst["point_idx"]))):
            if len(available):
                dropped_after_assignment.append({
                    "label": inst["label"], "observations": inst["observations"],
                    "points_before": int(len(inst["point_idx"])), "points_left": int(len(available))})
            continue
        new_index = len(kept)
        inst["point_idx"] = available
        inst["id"] = new_index
        owner[available] = new_index
        kept.append(inst)

    if not kept:
        raise RuntimeError("3D fusion removed every node-first candidate")
    instance_of_point = np.full(len(points), -1, dtype=np.int32)
    for i, inst in enumerate(kept):
        inst["id"] = i
        instance_of_point[inst["point_idx"]] = i
    ctx.state["instances"] = kept
    ctx.state["instance_of_point"] = instance_of_point
    ctx.state["seg_mode"] = "node_first"

    np.savez_compressed(out_dir / "final_instances.npz",
                        **{f"instance_{i:04d}": inst["point_idx"].astype(np.uint32)
                           for i, inst in enumerate(kept)})
    final_json = [{k: v for k, v in inst.items() if k != "point_idx"}
                  | {"point_count": int(len(inst["point_idx"]))} for inst in kept]
    for record in pair_records:
        if record["pair_id"] in verified_by_id:
            record["vlm_decision"] = verified_by_id[record["pair_id"]]
    _atomic_json(out_dir / "fusion_pairs.json", {
        "pairs": pair_records, "ambiguous_count": len(ambiguous),
        "vlm_model_calls": model_calls, "chain_rejections": chain_rejections,
        "dropped_after_point_assignment": dropped_after_assignment,
    })
    _atomic_json(out_dir / "final_instances.json", {"instances": final_json})
    coverage = float((instance_of_point >= 0).mean())
    ctx.state["_last_summary"] = (
        f"node-first 3D fusion: {len(candidates)} observations -> {len(kept)} instances; "
        f"point coverage {coverage:.0%}; {model_calls} ambiguity-verification calls"
    )
    ctx.state["_last_output"] = {
        "input_candidates": len(candidates), "instances": len(kept),
        "point_coverage": round(coverage, 4), "ambiguous_pairs": len(ambiguous),
        "verification_calls": model_calls,
    }
    return ctx


@register("pc_node_first_build_graph")
def pc_node_first_build_graph(ctx: PipelineContext) -> PipelineContext:
    """Delegate to the original builder, then retain node-first confidence."""
    from .pc_graph import pc_build_graph

    ctx = pc_build_graph(ctx)
    instances = ctx.state.get("instances") or []
    if ctx.graph is not None:
        for node, inst in zip(ctx.graph.nodes, instances):
            node.confidence = float(inst.get("confidence", 1.0))
    summary = ctx.state.get("_last_summary") or "graph assembly complete"
    ctx.state["_last_summary"] = summary + "; node-first confidence retained"
    return ctx
