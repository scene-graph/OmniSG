"""Inspectable node-first image scene graph pipeline.

Each operator writes a versioned JSON artifact before returning. The original
triplet-first operators remain separate and unchanged.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import os
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps

from ..core.context import PipelineContext
from ..core.registry import register
from ..core.schema import SCHEMA_VERSION, Edge, Meta, Node, SceneGraph
from ..llm import LLMClient, resolve_model
from .image_relation_batch import (EDGE_BATCH_SYSTEM, RELATION_EVIDENCE_GUIDANCE,
                                   draw_batch, group_tasks, predict_batch)
from .image_node_sam3 import SAM3_VERIFY_SYSTEM, unified_sam3

STAGE_VERSION = "1"
DISCOVERY_SYSTEM = """You discover objects in an image for a scene graph. Identify visible, independently localizable entity instances. List separate instances of the same class when they have clear individual boundaries and each is meaningful as a separate scene entity. For densely clustered, hard-to-separate small elements typically understood as a group or a serving, prefer one group or whole-object node and do not enumerate every piece, flake, grain, or individual item. Examples include almond flakes on oatmeal, a pile of broccoli, pieces of meat within one dish, and a pile of rice grains or nuts. An element may be listed separately if visibly distinct and independent, or if it participates in a meaningful separate action, use, or relation. Do not ignore a small object merely because it is small: identifiable independent items such as glasses, phones, keys, or utensils should still be listed separately. Do not list both a group and many of its tiny members unless an individual member has a clear independent identity or relationship. Do not output relationships, boxes, or inferred invisible entities. For every instance give a concise lowercase class label, a unique instance name, a referring expression that distinguishes it spatially or visually, visible attributes, and discovery confidence from 0 to 1. Return strict JSON only: {\"nodes\":[{\"name\":\"person1\",\"label\":\"person\",\"referring_expression\":\"the person on the left wearing a blue shirt\",\"attributes\":[\"blue shirt\"],\"confidence\":0.9}]}"""
DISCOVERY_USER = "Discover nodes only in this image. Do not describe relations."
SUPPLEMENTAL_DISCOVERY_SYSTEM = """You audit an image for visible, independently localizable object instances missing from an existing scene-node inventory. Use the clean image as visual evidence and the annotated image only to understand which physical instances are already recorded. Do not return an existing physical instance under another name. Objects may overlap or lie inside existing boxes, so overlap alone does not mean an object is already represented. Look carefully for visually distinguishable missing objects that are meaningful independent scene entities, including small, background, partially occluded, wall-mounted, floor-level, and container-contained objects. Maintain the same granularity as the existing node inventory. If an existing node describes a group of small elements or a serving of food, do not enumerate every constituent piece, flake, grain, or individual item as a new node. For tightly clustered, hard-to-separate similar elements normally understood as a group, prefer a single group node. An object may be reported separately when it is clearly independent with distinct boundaries, or has a meaningful separate action, use, or relation. Do not ignore an identifiable independent object merely because it is small, including glasses, phones, keys, and utensils. A second physically distinct group is not a duplicate merely because it has the same category. Do not return both a group and many tiny members unless a member has a clear independent identity or relationship. Also inspect people for visible facial organs and body parts, including eyes, noses, ears, mouths, the torso, arms, hands, legs, and feet. These body parts may be separate nodes even when the person is already recorded, provided they are visibly distinguishable and independently localizable; when allowed_object_labels is supplied, only use categories in that list. Do not infer hidden body parts. Also inspect each person for visible clothing and worn accessories, including jackets, coats, shirts, pants, shorts, shoes, socks, gloves, hats, helmets, glasses, and bags worn by the person. Report distinct visible clothing and accessory instances separately even when their wearer is already recorded. Describe which person wears each item and its visible features in the referring expression. Choose the most specific visually supported label from allowed_object_labels when supplied; do not invent labels or infer hidden items. Do not output relationships or boxes. Do not turn colors, materials, or other non-independent object parts into nodes. Return strict JSON only: {\"new_nodes\":[{\"name\":\"book1\",\"label\":\"book\",\"referring_expression\":\"the closed book on the right table\",\"attributes\":[\"closed\"],\"confidence\":0.8,\"reason_missed\":\"small object\"}],\"retry_existing\":[]}. If no missing instance is visible, return empty arrays."""
DUPLICATE_VERIFICATION_SYSTEM = """You decide whether each red TARGET box and blue REFERENCE box in a numbered image panel cover the same physical object instance. Different labels may be synonyms, but overlapping or contained boxes can also represent distinct objects such as a lamp and a table. Use the image evidence, labels, instance descriptions, and boxes. Return delete only when TARGET duplicates REFERENCE; otherwise return keep. Only TARGET may be deleted. Return every supplied pair_id exactly once as strict JSON: {\"results\":[{\"pair_id\":\"duplicate_pair_0001\",\"target_temp_id\":\"supplemental_r01_0001\",\"action\":\"keep\",\"duplicate_of\":null,\"confidence\":0.9,\"reason\":\"...\"}]}. Allowed actions are keep and delete. For delete, duplicate_of must equal that panel's reference temp_id; for keep, duplicate_of must be null."""
GROUND_SYSTEM = """Locate the requested entity instance in the image. Use both its class and referring expression. Return strict JSON: {\"found\":true,\"bbox_1000\":[x0,y0,x1,y1],\"confidence\":0.9}. Coordinates are normalized to 0..1000 in xyxy order. If this instance cannot be uniquely located, return {\"found\":false,\"reason\":\"...\"}."""
GROUND_GROUP_SYSTEM = """Jointly locate every requested entity instance in the image. All targets are distinct instances of the same class. Compare their referring expressions, attributes, and spatial cues before assigning boxes. Return each requested temp_id exactly once and do not reuse one physical object for multiple targets. Each box must tightly bound only its target. Coordinates are normalized to 0..1000 in xyxy order. Return strict JSON only: {\"results\":[{\"temp_id\":\"candidate_0001\",\"found\":true,\"bbox_1000\":[x0,y0,x1,y1],\"confidence\":0.9}]}. If a target cannot be uniquely located, return found=false with a reason for that target."""
GROUND_REFINEMENT_SYSTEM = """You refine proposed object grounding boxes. You receive a clean original image, the same image with initial boxes and target IDs, and JSON descriptions of distinct same-class targets. For every target, check the physical instance, referring expression, box coverage, and duplicate assignment. Keep an accurate box unchanged. Return a corrected box when the initial box is shifted, too loose, too tight, duplicated, or assigned to the wrong instance. Targets marked frozen are established instances included for comparison; return keep for them and never move their boxes. Do not change an accurate box merely to produce a different answer. Return ambiguous when the instance cannot be uniquely identified and not_found when it is not visible. Coordinates use normalized 0..1000 xyxy format. Return strict JSON only: {\"group_id\":\"...\",\"results\":[{\"temp_id\":\"candidate_0001\",\"action\":\"keep\",\"refined_bbox_1000\":[x0,y0,x1,y1],\"issues\":[],\"confidence\":0.9,\"reason\":\"...\"}]}. Allowed actions are keep, refine, ambiguous, and not_found. Return every requested temp_id exactly once."""
GROUND_REFINEMENT_SYSTEM += "\nImage 1 is the original full image, image 2 is the same full image with boxes, and image 3 contains separate local crops for inspection only. All returned refined_bbox_1000 coordinates must be relative to the full original image (images 1 and 2), never to the crop image."
SMALL_REFINEMENT_SYSTEM = """Refine the marked small object boxes. Image 1 is the original image, image 2 is an enlarged clean context crop, and image 3 is the same crop with initial boxes. Locate the actual targets in the clean crop before assessing the boxes. Do not assume a target lies inside its initial box. Compare distinct same-class targets and do not assign them to the same physical instance. Frozen targets are context only and must be kept. Return keep, refine, ambiguous, or not_found for every supplied temp_id exactly once. For refine return refined_bbox_1000 relative to the entire context crop, in normalized 0..1000 xyxy coordinates, not original image coordinates. Use strict JSON: {\"group_id\":\"...\",\"results\":[{\"temp_id\":\"...\",\"action\":\"refine\",\"refined_bbox_1000\":[x0,y0,x1,y1],\"issues\":[],\"confidence\":0.9,\"reason\":\"...\"}]}"""
EDGE_SYSTEM = """Judge only the relation(s) directly visible between the marked A and B instances. For this pair, choose only one natural, visually well-supported subject-to-object direction. Multiple predicates are allowed only in that chosen direction: every relation must have the same subject and object. Never also return relations in the reverse direction. Do not invent nodes or infer from class priors. Return strict JSON with the same task_id: {\"task_id\":\"...\",\"relations\":[{\"subject\":\"A\",\"predicate\":\"...\",\"object\":\"B\",\"confidence\":0.8}]}. Return an empty relations list when evidence is insufficient."""
EDGE_SYSTEM += "\n\n" + RELATION_EVIDENCE_GUIDANCE

_STAGE_INPUTS = {
    "node_discovery": [],
    "grounding": ["01_node_candidates.json"],
    "supplemental_discovery": ["01_node_candidates.json", "02_grounding_results.json",
                               "01_node_discovery_evidence.json"],
    "reconciliation": ["01_node_candidates.json", "02_grounding_results.json"],
    "pair_proposal": ["03_reconciled_nodes.json"],
    "pair_visualization": ["03_reconciled_nodes.json", "04_pair_proposal_records.json"],
    "edge_prediction": ["03_reconciled_nodes.json", "04_pair_proposal_records.json",
                        "05_pair_visualization.json"],
    "edge_validation": ["03_reconciled_nodes.json", "04_pair_proposal_records.json",
                        "06_edge_results.json"],
    "graph_assembly": ["03_reconciled_nodes.json", "06_edge_results.json",
                        "07_validated_edges.json"],
}

_OPTIONAL_STAGE_INPUTS = {
    "reconciliation": ["02e_supplemental_discovery.json"],
}


def _input_fingerprints(run_dir: Path, stage: str) -> dict[str, str]:
    result = {}
    for name in _STAGE_INPUTS[stage]:
        path = run_dir / name
        if not path.is_file():
            raise ValueError(f"stage {stage} is missing required input artifact: {path}")
        result[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    for name in _OPTIONAL_STAGE_INPUTS.get(stage, []):
        path = run_dir / name
        if path.is_file():
            result[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if stage == "edge_prediction":
        visual_index = json.loads((run_dir / "05_pair_visualization.json").read_text(encoding="utf-8"))["data"]
        for row in visual_index["images"]:
            image_path = Path(row["path"])
            if not image_path.is_file():
                raise ValueError(f"pair image is missing: {image_path}")
            result[f"pair_image:{row['pair_id']}"] = hashlib.sha256(image_path.read_bytes()).hexdigest()
    return result


def _cfg(ctx: PipelineContext) -> dict:
    return (ctx.config.get("image") or {}).get("node_first") or {}



VOCABULARY_INSTRUCTIONS = """Choose every label exactly from allowed_object_labels. The list is a category constraint, not evidence that an object exists. Only report visually supported instances. Report each physical instance once, choosing the most specific category supported by the image, or a suitable broader category when uncertain. Keep different physical instances separate even if they share a label."""
HISTORY_INSTRUCTIONS = """Continue the first discovery conversation by finding missing instances. The latest existing_nodes inventory in the current user message supersedes the earlier answer: grounding and refinement may have corrected it. Use the earlier conversation as context. New labels must still belong to allowed_object_labels when supplied. Only return the supplemental JSON schema requested here."""


def _allowed_object_labels(settings: dict) -> list[str]:
    cfg = settings.get("object_vocabulary", {}) or {}
    if not cfg.get("enabled", False):
        return []
    path = Path(cfg.get("path", "configs/gqa200_objects.json")).expanduser()
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[2] / path
    data = json.loads(path.read_text(encoding="utf-8"))
    labels = data.get("labels") if isinstance(data, dict) else data
    if (not isinstance(labels, list) or not labels or
            any(not isinstance(label, str) or not label.strip() for label in labels)):
        raise ValueError(f"object vocabulary must contain a non-empty labels array: {path}")
    return list(dict.fromkeys(label.strip().lower() for label in labels))


def _discovery_user_prompt(settings: dict) -> str:
    labels = _allowed_object_labels(settings)
    # Optional description of an unusual camera (e.g. point-cloud ceiling/top-down renders);
    # absent for ordinary images, so their prompt is unchanged.
    context = str(settings.get("view_context") or "").strip()
    base = DISCOVERY_USER + ("\nView context: " + context if context else "")
    if not labels:
        return base
    return base + "\n" + VOCABULARY_INSTRUCTIONS + "\n" + json.dumps(
        {"allowed_object_labels": labels}, ensure_ascii=False
    )


def _first_discovery_history(run_dir: Path, source_image: str) -> list[dict]:
    evidence = json.loads((run_dir / "01_node_discovery_evidence.json").read_text())
    return [
        {"role": "user", "content": evidence["system_prompt"] + "\n" + evidence["user_prompt"],
         "images": [source_image]},
        {"role": "assistant", "content": json.dumps(evidence["raw_response"], ensure_ascii=False)},
    ]

def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    tmp.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
                   encoding="utf-8")
    os.replace(tmp, path)


def _append_failures(path: Path, rows: list[dict]) -> None:
    previous = []
    if path.exists():
        previous = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    merged = {json.dumps(row, sort_keys=True, ensure_ascii=False): row for row in previous + rows}
    _jsonl(path, [merged[key] for key in sorted(merged)])


def _read_json(path: Path, expected_hash: str) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("source_image_hash") != expected_hash or data.get("stage_version") != STAGE_VERSION:
        raise ValueError(f"stale or incompatible artifact: {path}")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema version in artifact: {path}")
    return data


def _runtime(ctx: PipelineContext) -> dict:
    if ctx.state.get("node_first_runtime"):
        return ctx.state["node_first_runtime"]
    if not ctx.source_file or not Path(ctx.source_file).is_file():
        raise ValueError("node-first image pipeline requires an existing image file")
    image_bytes = Path(ctx.source_file).read_bytes()
    source_hash = hashlib.sha256(image_bytes).hexdigest()
    settings = _cfg(ctx)
    run_dir = settings.get("run_dir") or ctx.config.get("run_dir")
    if not run_dir:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run_dir = str(Path("outputs/node_first_pairwise") / f"run_{stamp}_{source_hash[:8]}")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    canonical_image = run_dir / "source_oriented.png"
    if canonical_image.exists():
        try:
            with Image.open(canonical_image) as image:
                image.verify()
        except Exception:
            canonical_image.unlink(missing_ok=True)
    if not canonical_image.exists():
        canonical_tmp = run_dir / f"source_oriented.tmp-{os.getpid()}.png"
        with Image.open(ctx.source_file) as source:
            ImageOps.exif_transpose(source).convert("RGB").save(canonical_tmp, format="PNG")
        os.replace(canonical_tmp, canonical_image)
    try:
        import subprocess
        revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                  text=True, check=False).stdout.strip() or None
    except Exception:
        revision = os.environ.get("OMNISG_GIT_REVISION")
    model_entry = resolve_model(ctx.model, ctx.config.get("registry"))
    ctx.model = model_entry["name"]
    effective_settings = {k: v for k, v in settings.items()
                          if k not in {"run_dir", "force_stage", "force_stages"}}
    config_payload = {
        "settings": effective_settings,
        "allowed_object_labels": _allowed_object_labels(settings),
        "model": {k: model_entry.get(k) for k in ("name", "provider", "model_id", "base_url")},
        "prompt_hashes": {
            **({"relate_anything_adapter":hashlib.sha256(
                Path(__file__).with_name("image_relate_anything.py").read_bytes()).hexdigest()}
               if effective_settings.get("edge_prediction", {}).get("backend") == "relate_anything" else {}),
            **({"sam3_verification":hashlib.sha256(SAM3_VERIFY_SYSTEM.encode()).hexdigest()}
               if effective_settings.get("sam3_grounding", {}).get("enabled", False) else {}),
            "node_discovery": hashlib.sha256((DISCOVERY_SYSTEM + _discovery_user_prompt(settings)).encode()).hexdigest(),
            "grounding": hashlib.sha256(
                (GROUND_SYSTEM + GROUND_GROUP_SYSTEM).encode()
            ).hexdigest(),
            "grounding_refinement": hashlib.sha256(
                (GROUND_REFINEMENT_SYSTEM + SMALL_REFINEMENT_SYSTEM).encode()
            ).hexdigest(),
            "supplemental_discovery": hashlib.sha256(
                (SUPPLEMENTAL_DISCOVERY_SYSTEM + HISTORY_INSTRUCTIONS).encode()
            ).hexdigest(),
            "supplemental_duplicate_verification": hashlib.sha256(
                (DUPLICATE_VERIFICATION_SYSTEM + "round_dedup_v2").encode()
            ).hexdigest(),
            "edge_prediction": hashlib.sha256(
                (EDGE_SYSTEM + EDGE_BATCH_SYSTEM).encode()
            ).hexdigest(),
        },
        "visualization_version": "v2",
    }
    config_json = json.dumps(config_payload, sort_keys=True, ensure_ascii=False, default=str)
    config_hash = hashlib.sha256(config_json.encode()).hexdigest()
    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("pipeline_mode") != "node_first_pairwise" or manifest.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("run directory has an incompatible pipeline or schema version")
        if manifest.get("source_image_hash") != source_hash:
            raise ValueError("run directory belongs to a different source image")
        if manifest.get("config_hash") != config_hash:
            raise ValueError("run directory config hash differs; choose a new run_dir")
    else:
        manifest = {
            "run_id": run_dir.name, "pipeline_mode": "node_first_pairwise",
            "schema_version": SCHEMA_VERSION,
            "source_image": str(Path(ctx.source_file).resolve()),
            "source_image_hash": source_hash, "git_revision": revision,
            "config_hash": config_hash, "model": ctx.model,
            "prompt_versions": {"node_discovery": "v1",
                                "grounding_refinement": "v1",
                                "supplemental_discovery": "v2_round_dedup",
                                "edge_prediction": "v4"},
            "completed_stages": [], "failed_stages": [],
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        _atomic_json(manifest_path, manifest)
    ctx.state["node_first_runtime"] = {"run_dir": str(run_dir), "source_image_hash": source_hash,
                                        "config_hash": config_hash, "manifest": manifest,
                                        "inference_image": str(canonical_image)}
    return ctx.state["node_first_runtime"]


def _start(ctx: PipelineContext, name: str) -> tuple[dict, Path, float, bool]:
    rt = _runtime(ctx)
    path = Path(rt["run_dir"])
    started = time.monotonic()
    force = _cfg(ctx).get("force_stage") == name or name in (_cfg(ctx).get("force_stages") or [])
    if force:
        stage_order = ["node_discovery", "grounding", "supplemental_discovery",
                       "reconciliation", "pair_proposal",
                       "pair_visualization", "edge_prediction", "edge_validation", "graph_assembly"]
        invalidated = stage_order[stage_order.index(name):]
        artifact_names = {
            "node_discovery": ["01_node_candidates.json", "01_node_discovery_evidence.json",
                               "01_node_discovery_rejections.json"],
            "grounding": ["02_initial_grounding_results.json",
                          "02_grounding_refinement_visualization.json",
                          "02_grounding_refinement_tasks.jsonl",
                          "02_grounding_refinement_results.json",
                          "02_grounding_results.json"],
            "supplemental_discovery": ["02b_supplemental_discovery_tasks.jsonl",
                                       "02b_supplemental_candidates.json",
                                       "02c_supplemental_grounding_results.json",
                                       "02d_duplicate_verification_tasks.jsonl",
                                       "02d_duplicate_verification_visualization.json",
                                       "02d_duplicate_verification_results.json",
                                       "02d_node_admission_decisions.json",
                                       "02e_supplemental_discovery.json"],
            "reconciliation": ["03_reconciled_nodes.json", "03_node_lineage.json"],
            "pair_proposal": ["04_pair_proposal_records.json", "04_pair_proposals.jsonl"],
            "pair_visualization": ["05_pair_visualization.json"],
            "edge_prediction": ["06_edge_results.json", "06_edge_results.jsonl", "06_edge_tasks.jsonl",
                                "06_edge_batches.jsonl"],
            "edge_validation": ["07_validated_edges.json", "07_validated_edges.jsonl",
                                "07_edge_validation_diff.jsonl", "07_edge_validation_summary.json"],
            "graph_assembly": ["08_scene_graph.json", "08_pipeline_summary.json", "08a_fine_naming.json"],
        }
        summary_names = [f"{stage}_summary.json" for stage in invalidated]
        for stage in invalidated:
            for artifact in artifact_names.get(stage, []):
                (path / artifact).unlink(missing_ok=True)
        for summary in summary_names:
            (path / summary).unlink(missing_ok=True)
        if "pair_visualization" in invalidated:
            import shutil
            shutil.rmtree(path / "05_pair_images", ignore_errors=True)
        if "grounding" in invalidated:
            import shutil
            shutil.rmtree(path / "02_grounding_refinement_images", ignore_errors=True)
            (path / "grounding_refinement_summary.json").unlink(missing_ok=True)
        if "edge_prediction" in invalidated:
            shutil.rmtree(path / "05_relation_batch_images", ignore_errors=True)
        if "supplemental_discovery" in invalidated:
            import shutil
            shutil.rmtree(path / "02b_supplemental_discovery_images", ignore_errors=True)
            shutil.rmtree(path / "02d_duplicate_verification_images", ignore_errors=True)
            (path / "02d_duplicate_verification_summary.json").unlink(missing_ok=True)
            for item in path.glob("02c_supplemental_round_*_refinement*"):
                if item.is_dir():
                    shutil.rmtree(item, ignore_errors=True)
                else:
                    item.unlink(missing_ok=True)
        if "node_discovery" in invalidated:
            (path / "failures.jsonl").unlink(missing_ok=True)
        rt["manifest"]["completed_stages"] = [
            stage for stage in rt["manifest"].get("completed_stages", [])
            if stage not in invalidated
        ]
        _atomic_json(path / "manifest.json", rt["manifest"])
    return rt, path, started, force


def _finish(ctx: PipelineContext, name: str, artifact: str, output: Any,
            input_count: int, output_count: int, failures: int, started: float,
            model_calls: int = 0, cache_hits: int = 0, cache_misses: int = 0) -> None:
    rt = _runtime(ctx)
    status_distribution: dict[str, int] = {}
    rows = output if isinstance(output, list) else output.get("results", []) if isinstance(output, dict) else []
    if isinstance(rows, list):
        for row in rows:
            if isinstance(row, dict):
                status = row.get("status")
                if status is None and "selected" in row:
                    status = "selected" if row["selected"] else "skipped"
                if status:
                    status_distribution[status] = status_distribution.get(status, 0) + 1
    skipped = status_distribution.get("skipped", 0) + status_distribution.get("pruned", 0)
    summary = {
        "stage": name, "stage_version": STAGE_VERSION,
        "status": "partial_success" if failures else "success",
        "input_count": input_count, "output_count": output_count,
        "success_count": max(0, output_count - failures), "failure_count": failures,
        "skipped_count": skipped, "status_distribution": status_distribution,
        "wall_time_seconds": round(time.monotonic() - started, 4),
        "model_api_call_count": model_calls, "cache_hit_count": cache_hits,
        "cache_miss_count": cache_misses, "config_hash": rt["config_hash"],
        "artifact_paths": [str(Path(rt["run_dir"]) / artifact)],
    }
    summary_file = Path(rt["run_dir"]) / f"{name}_summary.json"
    _atomic_json(summary_file, summary)
    manifest = rt["manifest"]
    completed = list(manifest.get("completed_stages", []))
    if name not in completed:
        completed.append(name)
    manifest["completed_stages"] = completed
    manifest["failed_stages"] = [s for s in manifest.get("failed_stages", []) if s != name]
    _atomic_json(Path(rt["run_dir"]) / "manifest.json", manifest)
    ctx.state["_last_summary"] = f"{name}: {output_count} outputs, {failures} failures"
    ctx.state["_last_output"] = output


def _reuse(ctx: PipelineContext, stage: str, artifact: str, state_key: str,
           force: bool) -> dict | None:
    rt = _runtime(ctx)
    path = Path(rt["run_dir"]) / artifact
    if force or not path.exists():
        return None
    if stage not in rt["manifest"].get("completed_stages", []):
        raise ValueError(f"artifact exists but stage is not complete in manifest: {path}")
    data = _read_json(path, rt["source_image_hash"])
    if data.get("config_hash") != rt["config_hash"]:
        raise ValueError(f"artifact config hash mismatch: {path}")
    if data.get("input_artifact_hashes") != _input_fingerprints(Path(rt["run_dir"]), stage):
        raise ValueError(f"artifact inputs changed since stage completion: {path}")
    if stage == "pair_visualization":
        _verify_pair_images(data["data"])
    if stage == "edge_prediction":
        for batch in data["data"].get("batches", []):
            if batch.get("image_sha256"):
                path = Path(batch["path"])
                if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != batch["image_sha256"]:
                    raise ValueError(f"relation batch image missing or changed: {path}")
    ctx.state[state_key] = data["data"]
    ctx.state[f"{state_key}_artifact"] = str(path)
    summary_path = Path(rt["run_dir"]) / f"{stage}_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["cache_hit_count"] = int(summary.get("cache_hit_count", 0)) + 1
        summary["last_run_cache_hit"] = True
        summary["last_resumed_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        _atomic_json(summary_path, summary)
    return data


def _ensure(ctx: PipelineContext, state_key: str, artifact: str) -> Any:
    if state_key in ctx.state:
        return ctx.state[state_key]
    rt = _runtime(ctx)
    path = Path(rt["run_dir"]) / artifact
    stage = {
        "01_node_candidates.json": "node_discovery",
        "02_grounding_results.json": "grounding",
        "02e_supplemental_discovery.json": "supplemental_discovery",
        "03_reconciled_nodes.json": "reconciliation",
        "04_pair_proposal_records.json": "pair_proposal",
        "05_pair_visualization.json": "pair_visualization",
        "06_edge_results.json": "edge_prediction",
        "07_validated_edges.json": "edge_validation",
    }[artifact]
    if stage not in rt["manifest"].get("completed_stages", []):
        raise ValueError(f"artifact exists but stage is not complete in manifest: {path}")
    data = _read_json(path, rt["source_image_hash"])
    if data.get("config_hash") != rt["config_hash"]:
        raise ValueError(f"artifact config hash mismatch: {path}")
    if data.get("input_artifact_hashes") != _input_fingerprints(Path(rt["run_dir"]), stage):
        raise ValueError(f"artifact inputs changed since stage completion: {path}")
    if stage == "pair_visualization":
        _verify_pair_images(data["data"])
    ctx.state[state_key] = data["data"]
    return data["data"]


def _verify_pair_images(data: dict) -> None:
    for row in data.get("images", []):
        path = Path(row["path"])
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != row.get("image_sha256"):
            raise ValueError(f"pair visualization artifact is missing or changed: {path}")


def _write_stage(ctx: PipelineContext, stage: str, artifact: str, state_key: str,
                 data: Any, input_count: int, output_count: int, failures: int,
                 started: float, model_calls: int = 0, force: bool = False) -> None:
    rt = _runtime(ctx)
    payload = {"stage": stage, "stage_version": STAGE_VERSION,
               "schema_version": SCHEMA_VERSION,
               "source_image_hash": rt["source_image_hash"],
               "config_hash": rt["config_hash"], "model": ctx.model,
               "input_artifact_hashes": _input_fingerprints(Path(rt["run_dir"]), stage),
               "data": data}
    _atomic_json(Path(rt["run_dir"]) / artifact, payload)
    ctx.state[state_key] = data
    _finish(ctx, stage, artifact, data, input_count, output_count, failures,
            started, model_calls=model_calls, cache_misses=1)


def _resolve_client(ctx: PipelineContext) -> tuple[dict, str]:
    entry = resolve_model(ctx.model, ctx.config.get("registry"))
    ctx.model = entry["name"]
    return entry, entry.get("model_id", entry["name"])


@register("node_first_discovery")
def node_first_discovery(ctx: PipelineContext) -> PipelineContext:
    rt, run_dir, started, force = _start(ctx, "node_discovery")
    reused = _reuse(ctx, "node_discovery", "01_node_candidates.json", "node_candidates", force)
    if reused:
        ctx.state["_last_summary"] = "node_discovery: resumed cached candidates"
        ctx.state["_last_output"] = reused["data"]
        return ctx
    entry, model_id = _resolve_client(ctx)
    user_prompt = _discovery_user_prompt(_cfg(ctx))
    allowed_labels = set(_allowed_object_labels(_cfg(ctx)))
    response = LLMClient(entry).chat_json(DISCOVERY_SYSTEM, user_prompt,
                                          images=[rt["inference_image"]])
    _atomic_json(run_dir / "01_node_discovery_evidence.json", {
        "prompt_version": "v1", "system_prompt": DISCOVERY_SYSTEM,
        "user_prompt": user_prompt, "model": model_id,
        "provider": entry.get("provider"), "raw_response": response,
    })
    source_nodes = response.get("nodes", [])
    if not isinstance(source_nodes, list):
        raise ValueError("node discovery response must contain a nodes array")
    candidates, seen = [], set()
    rejected_labels = []
    for index, item in enumerate(source_nodes):
        if not isinstance(item, dict):
            continue
        label = str(item.get("label") or "").strip().lower()
        name = str(item.get("name") or "").strip()
        referring = str(item.get("referring_expression") or "").strip()
        if not label:
            continue
        if allowed_labels and label not in allowed_labels:
            rejected_labels.append({"raw_candidate": item, "reason": "label_outside_vocabulary"})
            continue
        temp_id = f"candidate_{index + 1:04d}"
        if temp_id in seen:
            raise ValueError(f"duplicate candidate id: {temp_id}")
        seen.add(temp_id)
        confidence = float(item.get("confidence", 0.5))
        if not 0 <= confidence <= 1:
            raise ValueError(f"invalid discovery confidence for {temp_id}")
        candidates.append({
            "temp_id": temp_id, "name": name or temp_id, "raw_label": label,
            "referring_expression": referring or name or label,
            "attributes": [str(a).strip() for a in item.get("attributes", []) if str(a).strip()],
            "discovery_confidence": confidence, "discovery_source": "primary",
        })
    _atomic_json(run_dir / "01_node_discovery_rejections.json", {"rejections": rejected_labels})
    _write_stage(ctx, "node_discovery", "01_node_candidates.json", "node_candidates",
                 candidates, 1, len(candidates), 0, started, 1)
    return ctx


def _bbox_from_response(raw: Any, width: int, height: int) -> list[float] | None:
    if not isinstance(raw, list) or len(raw) != 4:
        return None
    try:
        coords = [float(v) for v in raw]
    except (TypeError, ValueError):
        return None
    if any(not math.isfinite(value) or not (0 <= value <= 1000) for value in coords):
        return None
    x0, y0, x1, y1 = coords
    if x1 <= x0 or y1 <= y0:
        return None
    return [round(x0 * width / 1000, 2), round(y0 * height / 1000, 2),
            round(x1 * width / 1000, 2), round(y1 * height / 1000, 2)]


def _grounding_record(candidate: dict, result: dict, width: int, height: int,
                      settings: dict, entry: dict, prompt: str, attempts: int,
                      mode: str) -> dict:
    box = (_bbox_from_response(result.get("bbox_1000"), width, height)
           if result.get("found", True) else None)
    confidence = float(result.get("confidence", 0.5)) if box else None
    failure_reason = None
    if box and (not math.isfinite(confidence) or not 0 <= confidence <= 1):
        box = None
        confidence = None
        failure_reason = "invalid_grounding_confidence"
    threshold = settings.get("grounding", {}).get("min_confidence")
    if box and threshold is not None and confidence < float(threshold):
        box = None
        confidence = None
        failure_reason = "below_min_confidence"
    elif not box and not failure_reason:
        failure_reason = str(result.get("reason") or "no_valid_bbox")
    return {
        "temp_id": candidate["temp_id"], "bbox_xyxy": box,
        "grounding_confidence": confidence, "backend": entry.get("name"),
        "attempts": attempts, "status": "grounded" if box else "ungrounded",
        "failure_reason": failure_reason, "grounding_mode": mode,
        "prompt": prompt, "raw_response": result,
    }


def _ground_one(args: tuple[dict, dict, str, int, int, dict]) -> dict:
    candidate, entry, source_file, width, height, settings = args
    prompt = (f"Locate this entity in the image.\n"
              f"Entity: {candidate['name']}\n"
              f"Entity class: {candidate['raw_label']}\n"
              f"Referring expression: {candidate['referring_expression']}\n"
              f"Attributes: {', '.join(candidate['attributes'])}")
    attempts = max(1, int(settings.get("grounding", {}).get("retry_count", 1)) + 1)
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            result = LLMClient(entry).chat_json(GROUND_SYSTEM, prompt, images=[source_file])
            return _grounding_record(candidate, result, width, height, settings, entry,
                                     prompt, attempt, "single")
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {str(exc)[:240]}"
    return {"temp_id": candidate["temp_id"], "bbox_xyxy": None,
            "grounding_confidence": None, "backend": entry.get("name"),
            "attempts": attempts, "status": "ungrounded", "failure_reason": last_error,
            "grounding_mode": "single", "prompt": prompt, "raw_response": None}


def _ground_group(args: tuple[list[dict], dict, str, int, int, dict, dict | None]) -> list[dict]:
    candidates, entry, source_file, width, height, settings, conflict_context = args
    targets = [{
        "temp_id": candidate["temp_id"],
        "name": candidate["name"],
        "class": candidate["raw_label"],
        "referring_expression": candidate["referring_expression"],
        "attributes": candidate["attributes"],
    } for candidate in candidates]
    prompt_parts = [
        "Jointly locate these distinct same-class entity instances.",
        "Targets:\n" + json.dumps(targets, ensure_ascii=False, indent=2),
    ]
    if conflict_context:
        previous = conflict_context.get("previous_conflicting") or []
        reserved = conflict_context.get("reserved_same_class") or []
        if previous:
            prompt_parts.append(
                "The following previous boxes were rejected because they described the same "
                "physical instance. Re-evaluate the targets and return distinct boxes:\n" +
                json.dumps(previous, ensure_ascii=False, indent=2)
            )
        if reserved:
            prompt_parts.append(
                "These boxes are already assigned to other same-class instances. Do not reuse "
                "them for the requested targets:\n" +
                json.dumps(reserved, ensure_ascii=False, indent=2)
            )
    prompt_parts.append(
        "Return one result for every target temp_id. Use found=false when the description does "
        "not uniquely identify a separate visible instance."
    )
    prompt = "\n\n".join(prompt_parts)
    attempts = max(1, int(settings.get("grounding", {}).get("retry_count", 1)) + 1)
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            response = LLMClient(entry).chat_json(
                GROUND_GROUP_SYSTEM, prompt, images=[source_file]
            )
            rows = response.get("results")
            if not isinstance(rows, list):
                raise ValueError("joint grounding response must contain a results array")
            expected = {candidate["temp_id"] for candidate in candidates}
            by_id: dict[str, dict] = {}
            duplicate_ids: set[str] = set()
            for row in rows:
                if not isinstance(row, dict):
                    continue
                temp_id = str(row.get("temp_id") or "")
                if temp_id not in expected:
                    continue
                if temp_id in by_id:
                    duplicate_ids.add(temp_id)
                    continue
                by_id[temp_id] = row
            records = []
            for candidate in candidates:
                temp_id = candidate["temp_id"]
                if temp_id in duplicate_ids:
                    row = {"found": False, "reason": "duplicate_temp_id_in_joint_response"}
                else:
                    row = by_id.get(temp_id, {
                        "found": False, "reason": "missing_from_joint_response",
                    })
                records.append(_grounding_record(
                    candidate, row, width, height, settings, entry, prompt, attempt,
                    "same_class_joint",
                ))
            return records
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {str(exc)[:240]}"
    return [{
        "temp_id": candidate["temp_id"], "bbox_xyxy": None,
        "grounding_confidence": None, "backend": entry.get("name"),
        "attempts": attempts, "status": "ungrounded", "failure_reason": last_error,
        "grounding_mode": "same_class_joint", "prompt": prompt, "raw_response": None,
    } for candidate in candidates]


def _ground_job(args: tuple[list[dict], dict, str, int, int, dict]) -> list[dict]:
    candidates, entry, source_file, width, height, settings = args
    if len(candidates) == 1:
        return [_ground_one((candidates[0], entry, source_file, width, height, settings))]
    return _ground_group((candidates, entry, source_file, width, height, settings, None))


def _bbox_similarity(a: list[float], b: list[float], width: int, height: int) -> dict:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    intersection = (max(0.0, min(ax1, bx1) - max(ax0, bx0)) *
                    max(0.0, min(ay1, by1) - max(ay0, by0)))
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - intersection
    center_a = ((ax0 + ax1) / 2, (ay0 + ay1) / 2)
    center_b = ((bx0 + bx1) / 2, (by0 + by1) / 2)
    diagonal = max(1.0, (width * width + height * height) ** 0.5)
    center_distance = (((center_a[0] - center_b[0]) ** 2 +
                        (center_a[1] - center_b[1]) ** 2) ** 0.5) / diagonal
    return {
        "iou": intersection / union if union else 0.0,
        "containment": intersection / min(area_a, area_b) if min(area_a, area_b) else 0.0,
        "normalized_center_distance": center_distance,
    }


def _boxes_conflict(a: list[float], b: list[float], width: int, height: int,
                    settings: dict) -> bool:
    metrics = _bbox_similarity(a, b, width, height)
    grounding = settings.get("grounding", {})
    iou_threshold = float(grounding.get("collision_iou_threshold", 0.80))
    containment_threshold = float(grounding.get("collision_containment_threshold", 0.90))
    center_threshold = float(grounding.get("collision_center_distance_threshold", 0.04))
    return (metrics["iou"] >= iou_threshold or
            (metrics["containment"] >= containment_threshold and
             metrics["normalized_center_distance"] <= center_threshold))


def _find_grounding_conflicts(candidates: list[dict], results: list[dict],
                              width: int, height: int, settings: dict) -> list[list[dict]]:
    result_by_id = {result["temp_id"]: result for result in results}
    by_label: dict[str, list[dict]] = {}
    for candidate in candidates:
        result = result_by_id.get(candidate["temp_id"], {})
        if result.get("status") == "grounded" and result.get("bbox_xyxy"):
            by_label.setdefault(candidate["raw_label"].strip().casefold(), []).append(candidate)
    components: list[list[dict]] = []
    for label_candidates in by_label.values():
        if len(label_candidates) < 2:
            continue
        adjacency = {candidate["temp_id"]: set() for candidate in label_candidates}
        for index, first in enumerate(label_candidates):
            for second in label_candidates[index + 1:]:
                first_box = result_by_id[first["temp_id"]]["bbox_xyxy"]
                second_box = result_by_id[second["temp_id"]]["bbox_xyxy"]
                if _boxes_conflict(first_box, second_box, width, height, settings):
                    adjacency[first["temp_id"]].add(second["temp_id"])
                    adjacency[second["temp_id"]].add(first["temp_id"])
        candidate_by_id = {candidate["temp_id"]: candidate for candidate in label_candidates}
        unseen = {temp_id for temp_id, neighbors in adjacency.items() if neighbors}
        while unseen:
            stack = [min(unseen)]
            component_ids: set[str] = set()
            while stack:
                temp_id = stack.pop()
                if temp_id in component_ids:
                    continue
                component_ids.add(temp_id)
                stack.extend(adjacency[temp_id] - component_ids)
            unseen -= component_ids
            components.append([candidate_by_id[temp_id] for temp_id in sorted(component_ids)])
    return components


def _normalized_box(box: list[float], width: int, height: int) -> list[int]:
    return [round(box[0] * 1000 / width), round(box[1] * 1000 / height),
            round(box[2] * 1000 / width), round(box[3] * 1000 / height)]


def _reject_unresolved_collisions(candidates: list[dict], results: list[dict],
                                  width: int, height: int, settings: dict) -> list[dict]:
    result_by_id = {result["temp_id"]: result for result in results}
    for component in _find_grounding_conflicts(candidates, results, width, height, settings):
        ranked = sorted(
            component,
            key=lambda candidate: (
                -float(result_by_id[candidate["temp_id"]].get("grounding_confidence") or 0),
                -float(candidate.get("discovery_confidence") or 0),
                candidate["temp_id"],
            ),
        )
        accepted: list[str] = []
        for candidate in ranked:
            temp_id = candidate["temp_id"]
            result = result_by_id[temp_id]
            conflicts_with = [accepted_id for accepted_id in accepted if _boxes_conflict(
                result["bbox_xyxy"], result_by_id[accepted_id]["bbox_xyxy"],
                width, height, settings,
            )]
            if not conflicts_with:
                accepted.append(temp_id)
                continue
            rejected_box = result["bbox_xyxy"]
            result.update({
                "bbox_xyxy": None,
                "grounding_confidence": None,
                "status": "ungrounded",
                "failure_reason": "same_class_bbox_collision_after_retry",
                "rejected_bbox_xyxy": rejected_box,
                "conflicting_temp_ids": conflicts_with,
            })
    return [result_by_id[candidate["temp_id"]] for candidate in candidates
            if candidate["temp_id"] in result_by_id]


_REFINEMENT_COLORS = [
    (220, 40, 40), (30, 110, 230), (20, 155, 75), (225, 135, 20),
    (150, 60, 200), (20, 165, 175), (210, 70, 145), (110, 110, 20),
]
_REFINEMENT_ACTIONS = {"keep", "refine", "ambiguous", "not_found"}
_REFINEMENT_ISSUES = {
    "wrong_instance", "duplicate_instance", "too_loose", "too_tight",
    "shifted", "class_mismatch", "partially_visible",
}


def _grounding_aux_payload(ctx: PipelineContext, stage: str, data: Any,
                           fingerprint_stage: str = "grounding") -> dict:
    rt = _runtime(ctx)
    return {
        "stage": stage, "stage_version": STAGE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "source_image_hash": rt["source_image_hash"],
        "config_hash": rt["config_hash"], "model": ctx.model,
        "input_artifact_hashes": _input_fingerprints(
            Path(rt["run_dir"]), fingerprint_stage
        ),
        "data": data,
    }


def _draw_grounding_refinement(source_file: str, candidates: list[dict],
                               initial_by_id: dict[str, dict], output_path: Path,
                               margin: float) -> dict:
    with Image.open(source_file) as source:
        full = ImageOps.exif_transpose(source).convert("RGB")
    font = ImageFont.load_default()
    annotated = full.copy()
    draw = ImageDraw.Draw(annotated)
    line_width = max(2, round(min(full.size) / 180))
    crop_rows: list[Image.Image] = []
    for index, candidate in enumerate(candidates):
        box = initial_by_id[candidate["temp_id"]].get("bbox_xyxy")
        if not box:
            continue
        color = _REFINEMENT_COLORS[index % len(_REFINEMENT_COLORS)]
        x0, y0, x1, y1 = box
        draw.rectangle((x0, y0, x1, y1), outline=color, width=line_width)
        label = f"{candidate['temp_id']} {candidate['name']}"
        text_box = draw.textbbox((x0, y0), label, font=font)
        text_y = max(0, y0 - (text_box[3] - text_box[1]) - 4)
        text_box = draw.textbbox((x0, text_y), label, font=font)
        draw.rectangle((text_box[0] - 2, text_box[1] - 2,
                        text_box[2] + 2, text_box[3] + 2), fill=color)
        draw.text((x0, text_y), label, fill="white", font=font)

        pad_x = max(8.0, (x1 - x0) * margin)
        pad_y = max(8.0, (y1 - y0) * margin)
        crop_box = (max(0, int(x0 - pad_x)), max(0, int(y0 - pad_y)),
                    min(full.width, int(x1 + pad_x)), min(full.height, int(y1 + pad_y)))
        crop = full.crop(crop_box)
        crop_draw = ImageDraw.Draw(crop)
        local_box = (x0 - crop_box[0], y0 - crop_box[1],
                     x1 - crop_box[0], y1 - crop_box[1])
        crop_draw.rectangle(local_box, outline=color, width=line_width)
        header_height = 20
        row = Image.new("RGB", (max(full.width, crop.width), crop.height + header_height), "white")
        row_draw = ImageDraw.Draw(row)
        row_draw.text((4, 3), label, fill=color, font=font)
        row.paste(crop, (0, header_height))
        crop_rows.append(row)

    canvas_width = max([annotated.width] + [row.width for row in crop_rows])
    canvas_height = max(1, sum(row.height for row in crop_rows))
    canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
    y_offset = 0
    for row in crop_rows:
        canvas.paste(row, (0, y_offset))
        y_offset += row.height
    output_path.parent.mkdir(parents=True, exist_ok=True)
    annotated.save(output_path, format="PNG")
    crop_path = output_path.with_name(output_path.stem + '__crops.png')
    canvas.save(crop_path, format="PNG")
    return {'image_sha256': hashlib.sha256(output_path.read_bytes()).hexdigest(),
            'crop_image': str(crop_path),
            'crop_image_sha256': hashlib.sha256(crop_path.read_bytes()).hexdigest()}


def _refinement_task(group_id: str, candidates: list[dict],
                     initial_by_id: dict[str, dict], width: int, height: int) -> dict:
    return {
        "task": "refine_grounding",
        "group_id": group_id,
        "coordinate_format": "normalized_xyxy_0_1000",
        "targets": [{
            "temp_id": candidate["temp_id"],
            "name": candidate["name"],
            "label": candidate["raw_label"],
            "referring_expression": candidate["referring_expression"],
            "attributes": candidate["attributes"],
            "frozen": bool(candidate.get("refinement_frozen", False)),
            "initial_bbox_1000": _normalized_box(
                initial_by_id[candidate["temp_id"]]["bbox_xyxy"], width, height
            ),
        } for candidate in candidates],
    }


def _invalid_refinement(candidate: dict, reason: str, prompt: str,
                        attempts: int, raw_response: Any = None) -> dict:
    return {
        "temp_id": candidate["temp_id"], "action": "fallback_initial",
        "refined_bbox_xyxy": None, "issues": [], "confidence": None,
        "reason": None, "valid": False, "failure_reason": reason,
        "attempts": attempts, "prompt": prompt, "raw_response": raw_response,
    }


def _small_refinement_context(candidate: dict, box: list, parents: list,
                              width: int, height: int, settings: dict) -> tuple:
    """Choose a spatially plausible enclosing head/person or a larger local crop."""
    label = candidate['raw_label'].strip().casefold()
    parent_labels = ({'head', 'face'} if label in {'eye', 'eyes', 'nose', 'mouth', 'ear', 'ears'}
                     else {'person', 'man', 'woman', 'boy', 'girl'} if label in {'hand', 'foot', 'shoe'}
                     else set())
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    options = []
    for parent, pb in parents:
        if parent.get('raw_label', '').strip().casefold() not in parent_labels:
            continue
        if pb[0] <= cx <= pb[2] and pb[1] <= cy <= pb[3]:
            area = (pb[2] - pb[0]) * (pb[3] - pb[1])
            if area > (box[2] - box[0]) * (box[3] - box[1]):
                options.append((area, parent['temp_id'], pb))
    if options:
        _, pid, pb = min(options, key=lambda item: (item[0], item[1]))
        margin = float(settings.get('parent_margin', .25))
        px, py = (pb[2] - pb[0]) * margin, (pb[3] - pb[1]) * margin
        rect = [max(0, math.floor(min(pb[0] - px, box[0]))),
                max(0, math.floor(min(pb[1] - py, box[1]))),
                min(width, math.ceil(max(pb[2] + px, box[2]))),
                min(height, math.ceil(max(pb[3] + py, box[3])))]
        return ('parent', pid), rect
    minimum = max(1, int(settings.get('min_context_pixels', 128)))
    factor = max(1.0, float(settings.get('context_box_scale', 4.0)))
    cw = min(width, max(minimum, (box[2] - box[0]) * factor))
    ch = min(height, max(minimum, (box[3] - box[1]) * factor))
    left = min(max(0, cx - cw / 2), width - cw)
    top = min(max(0, cy - ch / 2), height - ch)
    return ('individual', candidate['temp_id']), [math.floor(left), math.floor(top),
                                                    math.ceil(left + cw), math.ceil(top + ch)]


def _small_refinement_images(source_file: str, group: list, initial_by_id: dict,
                             crop: list, clean_path: Path, marked_path: Path,
                             target_pixels: int) -> dict:
    with Image.open(source_file) as source:
        original = ImageOps.exif_transpose(source).convert('RGB')
    region = original.crop(tuple(crop))
    scale = target_pixels / max(region.size)
    region = region.resize((max(1, round(region.width * scale)),
                            max(1, round(region.height * scale))), Image.Resampling.LANCZOS)
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    region.save(clean_path)
    marked = region.copy()
    draw = ImageDraw.Draw(marked)
    font = ImageFont.load_default()
    sx, sy = region.width / (crop[2] - crop[0]), region.height / (crop[3] - crop[1])
    for i, candidate in enumerate(group):
        b = initial_by_id[candidate['temp_id']]['bbox_xyxy']
        xy = [(b[0] - crop[0]) * sx, (b[1] - crop[1]) * sy,
              (b[2] - crop[0]) * sx, (b[3] - crop[1]) * sy]
        color = _REFINEMENT_COLORS[i % len(_REFINEMENT_COLORS)]
        draw.rectangle(xy, outline=color, width=3)
        draw.text((xy[0], max(0, xy[1] - 14)), candidate['temp_id'], fill=color, font=font,
                  stroke_width=1, stroke_fill='white')
    marked.save(marked_path)
    return {'crop_bbox_xyxy': crop, 'clean_image': str(clean_path),
            'marked_image': str(marked_path), 'local_size': list(region.size),
            'clean_sha256': hashlib.sha256(clean_path.read_bytes()).hexdigest(),
            'marked_sha256': hashlib.sha256(marked_path.read_bytes()).hexdigest()}


def _refine_grounding_group(args: tuple[str, list[dict], dict[str, dict], dict,
                                          str, str, int, int, dict]) -> list[dict]:
    (group_id, candidates, initial_by_id, entry, source_file, evidence_image,
     width, height, settings, *optional) = args
    local = optional[0] if optional else None
    ordinary = optional[1] if len(optional) > 1 else None
    task = _refinement_task(group_id, candidates, initial_by_id, width, height)
    if ordinary:
        task['coordinate_reference'] = 'full_original_image'
    if local:
        crop = local['crop_bbox_xyxy']
        cw, ch = crop[2] - crop[0], crop[3] - crop[1]
        task['coordinate_format'] = 'local_crop_normalized_xyxy_0_1000'
        for row in task['targets']:
            b = initial_by_id[row['temp_id']]['bbox_xyxy']
            row['initial_bbox_1000'] = _normalized_box(
                [b[0]-crop[0], b[1]-crop[1], b[2]-crop[0], b[3]-crop[1]], cw, ch)
    prompt = json.dumps(task, ensure_ascii=False, indent=2)
    refine_settings = settings.get("grounding_refinement", {})
    attempts = max(1, int(refine_settings.get("retry_count", 1)) + 1)
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            response = LLMClient(entry).chat_json(
                SMALL_REFINEMENT_SYSTEM if local else GROUND_REFINEMENT_SYSTEM, prompt,
                images=[source_file, local['clean_image'], local['marked_image']] if local
                       else [source_file, evidence_image, ordinary['crop_image']] if ordinary
                       else [source_file, evidence_image],
            )
            rows = response.get("results")
            if not isinstance(rows, list):
                raise ValueError("grounding refinement response must contain a results array")
            expected = {candidate["temp_id"] for candidate in candidates}
            by_id: dict[str, dict] = {}
            duplicate_ids: set[str] = set()
            for row in rows:
                if not isinstance(row, dict):
                    continue
                temp_id = str(row.get("temp_id") or "")
                if temp_id not in expected:
                    continue
                if temp_id in by_id:
                    duplicate_ids.add(temp_id)
                    continue
                by_id[temp_id] = row
            parsed = []
            for candidate in candidates:
                temp_id = candidate["temp_id"]
                if temp_id in duplicate_ids:
                    parsed.append(_invalid_refinement(
                        candidate, "duplicate_temp_id_in_refinement_response",
                        prompt, attempt, response,
                    ))
                    continue
                row = by_id.get(temp_id)
                if row is None:
                    parsed.append(_invalid_refinement(
                        candidate, "missing_from_refinement_response",
                        prompt, attempt, response,
                    ))
                    continue
                action = str(row.get("action") or "").strip().lower()
                if action not in _REFINEMENT_ACTIONS:
                    parsed.append(_invalid_refinement(
                        candidate, "invalid_refinement_action",
                        prompt, attempt, row,
                    ))
                    continue
                try:
                    confidence = float(row.get("confidence", 0.5))
                except (TypeError, ValueError):
                    confidence = float("nan")
                if not math.isfinite(confidence) or not 0 <= confidence <= 1:
                    parsed.append(_invalid_refinement(
                        candidate, "invalid_refinement_confidence",
                        prompt, attempt, row,
                    ))
                    continue
                issues_raw = row.get("issues", [])
                if not isinstance(issues_raw, list):
                    parsed.append(_invalid_refinement(
                        candidate, "invalid_refinement_issues",
                        prompt, attempt, row,
                    ))
                    continue
                issues = [str(issue).strip().lower() for issue in issues_raw
                          if str(issue).strip().lower() in _REFINEMENT_ISSUES]
                refined_box = None
                if action == "keep":
                    refined_box = initial_by_id[temp_id]["bbox_xyxy"]
                elif action == "refine":
                    refined_box = _bbox_from_response(row.get("refined_bbox_1000"),
                        cw if local else width, ch if local else height)
                    if refined_box is not None and local:
                        refined_box = [refined_box[0]+crop[0], refined_box[1]+crop[1],
                                       refined_box[2]+crop[0], refined_box[3]+crop[1]]
                    if refined_box is None:
                        parsed.append(_invalid_refinement(
                            candidate, "invalid_refined_bbox",
                            prompt, attempt, row,
                        ))
                        continue
                parsed.append({
                    "temp_id": temp_id, "action": action,
                    "refined_bbox_xyxy": refined_box,
                    "issues": issues, "confidence": confidence,
                    "reason": str(row.get("reason") or "").strip(),
                    "valid": True, "failure_reason": None,
                    "attempts": attempt, "prompt": prompt, "raw_response": row,
                })
            return parsed
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {str(exc)[:240]}"
    return [_invalid_refinement(candidate, last_error or "refinement_failed",
                                prompt, attempts)
            for candidate in candidates]


def _apply_grounding_refinements(candidates: list[dict], initial_results: list[dict],
                                 refinements: list[dict], width: int, height: int,
                                 settings: dict) -> list[dict]:
    initial_by_id = {result["temp_id"]: result for result in initial_results}
    refinement_by_id = {result["temp_id"]: result for result in refinements}
    threshold = float(settings.get("grounding_refinement", {}).get(
        "apply_confidence_threshold", 0.75
    ))
    keep_ambiguous = bool(settings.get("grounding_refinement", {}).get(
        "keep_original_on_ambiguous", True
    ))
    final_results = []
    for candidate in candidates:
        temp_id = candidate["temp_id"]
        initial = dict(initial_by_id[temp_id])
        initial_box = initial.get("bbox_xyxy")
        initial["initial_bbox_xyxy"] = initial_box
        initial["initial_grounding_confidence"] = initial.get("grounding_confidence")
        refinement = refinement_by_id.get(temp_id)
        if not initial_box or refinement is None:
            initial.update({
                "refinement_action": "fallback_initial",
                "refinement_status": "not_applicable" if not initial_box else "missing",
                "refinement_confidence": None, "refinement_issues": [],
                "refinement_reason": None, "refined_bbox_xyxy": None,
            })
            final_results.append(initial)
            continue
        if candidate.get("refinement_frozen"):
            initial.update({
                "refinement_action": "keep", "refinement_status": "kept",
                "refinement_confidence": refinement.get("confidence"),
                "refinement_issues": refinement.get("issues", []),
                "refinement_reason": (
                    "established instance frozen during supplemental verification"
                ),
                "refinement_failure_reason": refinement.get("failure_reason"),
                "refined_bbox_xyxy": initial_box,
            })
            final_results.append(initial)
            continue
        action = refinement["action"] if refinement.get("valid") else "fallback_initial"
        confidence = refinement.get("confidence")
        apply_action = (refinement.get("valid") and confidence is not None and
                        confidence >= threshold)
        status = "fallback_initial"
        if action == "keep" and apply_action:
            status = "kept"
        elif action == "refine" and apply_action:
            initial["bbox_xyxy"] = refinement["refined_bbox_xyxy"]
            initial["grounding_confidence"] = confidence
            initial["status"] = "grounded"
            initial["failure_reason"] = None
            status = "applied"
        elif action == "ambiguous" and apply_action:
            if not keep_ambiguous:
                initial["bbox_xyxy"] = None
            initial["status"] = "ambiguous"
            initial["failure_reason"] = "refinement_ambiguous"
            status = "ambiguous"
        elif action == "not_found" and apply_action:
            initial["bbox_xyxy"] = None
            initial["grounding_confidence"] = None
            initial["status"] = "ungrounded"
            initial["failure_reason"] = "refinement_not_found"
            status = "not_found"
        initial.update({
            "refinement_action": action,
            "refinement_status": status,
            "refinement_confidence": confidence,
            "refinement_issues": refinement.get("issues", []),
            "refinement_reason": refinement.get("reason"),
            "refinement_failure_reason": refinement.get("failure_reason"),
            "refined_bbox_xyxy": refinement.get("refined_bbox_xyxy"),
        })
        final_results.append(initial)

    reject_duplicates = bool(settings.get("grounding_refinement", {}).get(
        "reject_duplicate_final_boxes", True
    ))
    if reject_duplicates:
        by_id = {result["temp_id"]: result for result in final_results}
        conflicts = _find_grounding_conflicts(candidates, final_results, width, height, settings)
        for group in conflicts:
            for candidate in group:
                result = by_id[candidate["temp_id"]]
                if result.get("refinement_status") != "applied":
                    continue
                result["bbox_xyxy"] = result["initial_bbox_xyxy"]
                result["grounding_confidence"] = result["initial_grounding_confidence"]
                result["refinement_status"] = "fallback_initial"
                result["refinement_failure_reason"] = "duplicate_final_bbox"
        final_results = [by_id[candidate["temp_id"]] for candidate in candidates]
    return _reject_unresolved_collisions(
        candidates, final_results, width, height, settings
    )


def _run_grounding_refinement(ctx: PipelineContext, candidates: list[dict],
                              initial_results: list[dict], entry: dict,
                              source_file: str, width: int, height: int,
                              settings: dict, run_dir: Path, *,
                              artifact_stem: str = "02_grounding_refinement",
                              image_dir_name: str = "02_grounding_refinement_images",
                              summary_name: str = "grounding_refinement_summary.json",
                              fingerprint_stage: str = "grounding",
                              group_tag: str = "refine",
                              context_candidates: list | None = None,
                              context_results: list | None = None) -> tuple[list[dict], int]:
    refine_settings = settings.get("grounding_refinement", {})
    if not bool(refine_settings.get("enabled", True)):
        return initial_results, 0
    started = time.monotonic()
    initial_by_id = {result["temp_id"]: result for result in initial_results}
    grounded = [candidate for candidate in candidates
                if initial_by_id[candidate["temp_id"]].get("status") == "grounded"
                and initial_by_id[candidate["temp_id"]].get("bbox_xyxy")]
    small_cfg = refine_settings.get('small_object', {}) or {}
    small_enabled = bool(small_cfg.get('enabled', True))
    ratio = float(small_cfg.get('max_bbox_area_ratio', .005))
    contexts = list(zip(context_candidates or [], context_results or [])) + list(zip(candidates, initial_results))
    parents = [(c, r['bbox_xyxy']) for c, r in contexts
               if r.get('status') == 'grounded' and r.get('bbox_xyxy')]
    grouped = {}
    for candidate in grounded:
        box = initial_by_id[candidate['temp_id']]['bbox_xyxy']
        area = (box[2] - box[0]) * (box[3] - box[1]) / max(1, width * height)
        label = candidate['raw_label'].strip().casefold()
        if small_enabled and area <= ratio:
            context_key, crop = _small_refinement_context(candidate, box, parents, width, height, small_cfg)
            key = ('small', label, context_key,
                   None if refine_settings.get('group_same_class', True) else candidate['temp_id'])
        else:
            crop = None
            key = ('ordinary', label if refine_settings.get('group_same_class', True) else candidate['temp_id'])
        if key not in grouped:
            grouped[key] = {'items': [], 'crop': crop}
        elif crop:
            prior = grouped[key]['crop']
            grouped[key]['crop'] = [min(prior[0], crop[0]), min(prior[1], crop[1]),
                                    max(prior[2], crop[2]), max(prior[3], crop[3])]
        grouped[key]['items'].append(candidate)

    image_dir = run_dir / image_dir_name
    margin = float(refine_settings.get("crop_margin", 0.20))
    tasks, visualizations, arguments = [], [], []
    for index, group_data in enumerate(grouped.values(), 1):
        group = group_data['items']
        label = group[0]["raw_label"].strip().casefold()
        group_id = f"{Path(ctx.source_file).stem}__{group_tag}_{index:04d}"
        image_path = image_dir / f"{group_id}.png"
        local = None
        ordinary = None
        if group_data['crop']:
            local = _small_refinement_images(source_file, group, initial_by_id, group_data['crop'],
                image_dir / f'{group_id}__clean.png', image_dir / f'{group_id}__marked.png',
                max(256, min(2048, int(small_cfg.get('target_pixels', 1024)))))
            image_path = Path(local['marked_image'])
            image_sha = local['marked_sha256']
        else:
            ordinary = _draw_grounding_refinement(source_file, group, initial_by_id, image_path, margin)
            image_sha = ordinary['image_sha256']
        task = _refinement_task(group_id, group, initial_by_id, width, height)
        if ordinary:
            task['coordinate_reference'] = 'full_original_image'
        if local:
            crop = local['crop_bbox_xyxy']
            task['coordinate_format'] = 'local_crop_normalized_xyxy_0_1000'
            for row in task['targets']:
                b = initial_by_id[row['temp_id']]['bbox_xyxy']
                row['initial_bbox_1000'] = _normalized_box([b[0]-crop[0], b[1]-crop[1],
                    b[2]-crop[0], b[3]-crop[1]], crop[2]-crop[0], crop[3]-crop[1])
        tasks.append({**task, "local_context": local, "ordinary_context": ordinary, "evidence_image": str(image_path),
                      "evidence_image_sha256": image_sha})
        visualizations.append({
            "group_id": group_id, "label": label,
            "temp_ids": [candidate["temp_id"] for candidate in group],
            "path": str(image_path), "image_sha256": image_sha, 'local_context': local,
            'ordinary_context': ordinary,
        })
        arguments.append((group_id, group, initial_by_id, entry, source_file,
                          str(image_path), width, height, settings, local, ordinary))
    workers = max(1, min(int(refine_settings.get("max_workers", 4)), len(arguments))) \
        if arguments else 1
    if arguments:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            grouped_results = list(pool.map(_refine_grounding_group, arguments))
    else:
        grouped_results = []
    refinements = [result for group in grouped_results for result in group]
    model_calls = sum(max((result.get("attempts", 1) for result in group), default=0)
                      for group in grouped_results)
    final_results = _apply_grounding_refinements(
        candidates, initial_results, refinements, width, height, settings
    )

    _jsonl(run_dir / f"{artifact_stem}_tasks.jsonl", tasks)
    _atomic_json(run_dir / f"{artifact_stem}_visualization.json",
                 _grounding_aux_payload(ctx, "grounding_refinement_visualization",
                                        {"images": visualizations}, fingerprint_stage))
    _atomic_json(run_dir / f"{artifact_stem}_results.json",
                 _grounding_aux_payload(ctx, "grounding_refinement", {
                     "results": refinements, "final_grounding": final_results,
                 }, fingerprint_stage))
    action_counts: dict[str, int] = {}
    for result in final_results:
        action = result.get("refinement_action", "fallback_initial")
        action_counts[action] = action_counts.get(action, 0) + 1
    _atomic_json(run_dir / summary_name, {
        "status": "success",
        "input_count": len(grounded), "group_count": len(grouped),
        "model_api_call_count": model_calls, "action_counts": action_counts,
        "applied_refinement_count": sum(
            result.get("refinement_status") == "applied" for result in final_results
        ),
        "fallback_count": sum(
            result.get("refinement_status") == "fallback_initial" for result in final_results
        ),
        "wall_time_seconds": round(time.monotonic() - started, 4),
        "config_hash": _runtime(ctx)["config_hash"],
    })
    return final_results, model_calls


@register("node_first_grounding")
def node_first_grounding(ctx: PipelineContext) -> PipelineContext:
    rt, run_dir, started, force = _start(ctx, "grounding")
    reused = _reuse(ctx, "grounding", "02_grounding_results.json", "grounding_results", force)
    if reused:
        ctx.state["_last_summary"] = "grounding: resumed cached results"
        ctx.state["_last_output"] = reused["data"]
        return ctx
    candidates = _ensure(ctx, "node_candidates", "01_node_candidates.json")
    settings = _cfg(ctx)
    if not candidates:
        results = []
        model_calls = 0
    else:
        entry, _ = _resolve_client(ctx)
        with Image.open(rt["inference_image"]) as image:
            width, height = image.size
        grounding_settings = settings.get("grounding", {})
        group_same_class = bool(grounding_settings.get("group_same_class", True))
        candidate_groups: list[list[dict]] = []
        if group_same_class:
            grouped: dict[str, list[dict]] = {}
            for candidate in candidates:
                grouped.setdefault(candidate["raw_label"].strip().casefold(), []).append(candidate)
            candidate_groups = list(grouped.values())
        else:
            candidate_groups = [[candidate] for candidate in candidates]
        arguments = [(group, entry, rt["inference_image"], width, height, settings)
                     for group in candidate_groups]
        workers = max(1, min(int(grounding_settings.get("workers", 4)), len(arguments)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            grouped_results = list(pool.map(_ground_job, arguments))
        results = [result for group_results in grouped_results for result in group_results]
        result_by_id = {result["temp_id"]: result for result in results}
        results = [result_by_id[candidate["temp_id"]] for candidate in candidates]
        model_calls = sum(max((result.get("attempts", 1) for result in group), default=0)
                          for group in grouped_results)

        collision_retries = max(0, int(grounding_settings.get("collision_retry_count", 1)))
        for retry_round in range(1, collision_retries + 1):
            conflict_groups = _find_grounding_conflicts(
                candidates, results, width, height, settings
            )
            if not conflict_groups:
                break
            current_by_id = {result["temp_id"]: result for result in results}
            retry_arguments = []
            for group in conflict_groups:
                group_ids = {candidate["temp_id"] for candidate in group}
                label = group[0]["raw_label"].strip().casefold()
                previous = [{
                    "temp_id": candidate["temp_id"],
                    "bbox_1000": _normalized_box(
                        current_by_id[candidate["temp_id"]]["bbox_xyxy"], width, height
                    ),
                } for candidate in group]
                reserved = []
                for candidate in candidates:
                    result = current_by_id.get(candidate["temp_id"], {})
                    if (candidate["temp_id"] not in group_ids and
                            candidate["raw_label"].strip().casefold() == label and
                            result.get("bbox_xyxy")):
                        reserved.append({
                            "temp_id": candidate["temp_id"],
                            "bbox_1000": _normalized_box(
                                result["bbox_xyxy"], width, height
                            ),
                        })
                context = {"previous_conflicting": previous,
                           "reserved_same_class": reserved}
                retry_arguments.append((group, entry, rt["inference_image"], width,
                                        height, settings, context))
            retry_workers = max(1, min(workers, len(retry_arguments)))
            with ThreadPoolExecutor(max_workers=retry_workers) as pool:
                retried_groups = list(pool.map(_ground_group, retry_arguments))
            for retried in retried_groups:
                model_calls += max((result.get("attempts", 1) for result in retried), default=0)
                for result in retried:
                    result["collision_retry_round"] = retry_round
                    current_by_id[result["temp_id"]] = result
            results = [current_by_id[candidate["temp_id"]] for candidate in candidates]

        results = _reject_unresolved_collisions(
            candidates, results, width, height, settings
        )
        _atomic_json(run_dir / "02_initial_grounding_results.json",
                     _grounding_aux_payload(ctx, "initial_grounding", results))
        results, refinement_calls = _run_grounding_refinement(
            ctx, candidates, results, entry, rt["inference_image"],
            width, height, settings, run_dir,
        )
        model_calls += refinement_calls
    failures = sum(r["status"] != "grounded" for r in results)
    _append_failures(run_dir / "failures.jsonl", [r for r in results if r["status"] != "grounded"])
    _write_stage(ctx, "grounding", "02_grounding_results.json", "grounding_results",
                 results, len(candidates), len(results), failures, started,
                 model_calls, force)
    return ctx


def _normalized_supplemental_label(label: str) -> str:
    return " ".join(str(label).strip().casefold().replace("_", " ").split())


def _supplemental_inventory(candidates: list[dict], results: list[dict],
                            width: int, height: int, settings: dict) -> list[dict]:
    result_by_id = {row["temp_id"]: row for row in results}
    inventory = []
    for candidate in candidates:
        result = result_by_id.get(candidate["temp_id"], {})
        box = result.get("bbox_xyxy")
        inventory.append({
            "temp_id": candidate["temp_id"],
            "name": candidate["name"],
            "label": candidate["raw_label"],
            "normalized_label": _normalized_supplemental_label(candidate["raw_label"]),
            "referring_expression": candidate["referring_expression"],
            "attributes": candidate.get("attributes", []),
            "bbox_1000": _normalized_box(box, width, height) if box else None,
            "status": result.get("status", "ungrounded"),
            "discovery_source": candidate.get("discovery_source", "primary"),
            "supplemental_round": candidate.get("supplemental_round"),
        })
    return inventory


def _draw_supplemental_views(source_file: str, inventory: list[dict],
                             output_dir: Path, round_number: int,
                             settings: dict) -> list[dict]:
    with Image.open(source_file) as source:
        full = ImageOps.exif_transpose(source).convert("RGB")
    output_dir.mkdir(parents=True, exist_ok=True)
    annotated = full.copy()
    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default()
    line_width = max(2, round(min(full.size) / 180))
    for index, item in enumerate(inventory):
        box = item.get("bbox_1000")
        if not box:
            continue
        pixel_box = [box[0] * full.width / 1000, box[1] * full.height / 1000,
                     box[2] * full.width / 1000, box[3] * full.height / 1000]
        color = _REFINEMENT_COLORS[index % len(_REFINEMENT_COLORS)]
        draw.rectangle(pixel_box, outline=color, width=line_width)
        text = f"{item['temp_id']} {item['label']}"
        x0, y0 = pixel_box[:2]
        text_box = draw.textbbox((x0, y0), text, font=font)
        text_y = max(0, y0 - (text_box[3] - text_box[1]) - 4)
        text_box = draw.textbbox((x0, text_y), text, font=font)
        draw.rectangle((text_box[0] - 2, text_box[1] - 2,
                        text_box[2] + 2, text_box[3] + 2), fill=color)
        draw.text((x0, text_y), text, fill="white", font=font)
    annotated_path = output_dir / f"round_{round_number:02d}_inventory.png"
    annotated.save(annotated_path, format="PNG")
    supplemental_cfg = settings.get("supplemental_discovery", {})
    views = []
    if bool(supplemental_cfg.get("full_image_audit", True)):
        views.append({
            "view_id": "full", "kind": "full_image_audit", "path": source_file,
            "focus_bbox_1000": [0, 0, 1000, 1000],
            "images": [source_file, str(annotated_path)],
            "annotated_path": str(annotated_path),
            "annotated_sha256": hashlib.sha256(annotated_path.read_bytes()).hexdigest(),
        })

    tile_cfg = supplemental_cfg.get("tile_discovery", {}) or {}
    if not bool(tile_cfg.get("enabled", False)):
        return views
    rows = max(1, min(4, int(tile_cfg.get("rows", 2))))
    columns = max(1, min(4, int(tile_cfg.get("columns", 2))))
    overlap = max(0.0, min(0.45, float(tile_cfg.get("overlap", 0.15))))
    cell_width, cell_height = full.width / columns, full.height / rows
    for row in range(rows):
        for column in range(columns):
            x0 = max(0, round(column * cell_width - cell_width * overlap))
            y0 = max(0, round(row * cell_height - cell_height * overlap))
            x1 = min(full.width, round((column + 1) * cell_width + cell_width * overlap))
            y1 = min(full.height, round((row + 1) * cell_height + cell_height * overlap))
            tile_path = output_dir / (
                f"round_{round_number:02d}_tile_{row + 1}_{column + 1}.png"
            )
            full.crop((x0, y0, x1, y1)).save(tile_path, format="PNG")
            views.append({
                "view_id": f"tile_{row + 1}_{column + 1}", "kind": "tile_audit",
                "path": str(tile_path),
                "focus_bbox_1000": _normalized_box(
                    [x0, y0, x1, y1], full.width, full.height
                ),
                "images": [source_file, str(annotated_path), str(tile_path)],
                "image_sha256": hashlib.sha256(tile_path.read_bytes()).hexdigest(),
            })
    return views


def _supplemental_discovery_call(args: tuple[dict, str, list[str], dict, list[dict]]) -> dict:
    entry, prompt, images, discovery_cfg, history = args
    attempts = max(1, int(discovery_cfg.get("retry_count", 1)) + 1)
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            response = LLMClient(entry).chat_json(
                SUPPLEMENTAL_DISCOVERY_SYSTEM + "\n" + HISTORY_INSTRUCTIONS, prompt,
                images=images, **({"history": history} if history else {})
            )
            if not isinstance(response.get("new_nodes", []), list):
                raise ValueError("supplemental discovery response must contain new_nodes array")
            if not isinstance(response.get("retry_existing", []), list):
                raise ValueError("supplemental discovery retry_existing must be an array")
            return {"response": response, "attempts": attempt, "error": None}
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {str(exc)[:240]}"
    return {"response": {"new_nodes": [], "retry_existing": []},
            "attempts": attempts, "error": last_error}


def _parse_supplemental_candidates(call_records: list[dict], round_number: int,
                                   settings: dict) -> tuple[list[dict], list[dict]]:
    cfg = settings.get("supplemental_discovery", {})
    threshold = float(cfg.get("min_discovery_confidence", 0.35))
    max_candidates = max(0, int(cfg.get("max_new_candidates", 12)))
    allowed_labels = set(_allowed_object_labels(settings))
    merged: dict[tuple[str, str], dict] = {}
    rejected = []
    for call in call_records:
        view_id = call["view_id"]
        for item in call["response"].get("new_nodes", []):
            if not isinstance(item, dict):
                continue
            label = " ".join(str(item.get("label") or "").strip().lower().split())
            name = str(item.get("name") or "").strip()
            referring = str(item.get("referring_expression") or "").strip()
            try:
                confidence = float(item.get("confidence", 0.5))
            except (TypeError, ValueError):
                confidence = float("nan")
            if not label or not math.isfinite(confidence) or not 0 <= confidence <= 1:
                rejected.append({"decision": "rejected_invalid_discovery", "view_id": view_id,
                                 "raw_candidate": item})
                continue
            if allowed_labels and label not in allowed_labels:
                rejected.append({"decision": "rejected_label_outside_vocabulary",
                                 "view_id": view_id, "raw_candidate": item})
                continue
            key = (_normalized_supplemental_label(label),
                   " ".join((referring or name or label).casefold().split()))
            candidate = merged.get(key)
            if candidate is None:
                candidate = {
                    "name": name, "raw_label": label,
                    "referring_expression": referring or name or label,
                    "attributes": [str(value).strip() for value in item.get("attributes", [])
                                   if str(value).strip()],
                    "discovery_confidence": confidence,
                    "discovery_source": "supplemental",
                    "supplemental_round": round_number,
                    "reason_missed": str(item.get("reason_missed") or "").strip(),
                    "evidence_view_ids": [view_id],
                }
                merged[key] = candidate
            else:
                if view_id not in candidate["evidence_view_ids"]:
                    candidate["evidence_view_ids"].append(view_id)
                candidate["discovery_confidence"] = max(
                    candidate["discovery_confidence"], confidence
                )
    ranked = sorted(merged.values(), key=lambda row: (
        -row["discovery_confidence"], -len(row["evidence_view_ids"]),
        row["raw_label"], row["referring_expression"],
    ))
    selected = []
    for candidate in ranked:
        if candidate["discovery_confidence"] < threshold:
            rejected.append({"decision": "rejected_low_discovery_confidence",
                             "candidate": candidate})
            continue
        if len(selected) >= max_candidates:
            rejected.append({"decision": "rejected_candidate_budget",
                             "candidate": candidate})
            continue
        candidate = dict(candidate)
        candidate["temp_id"] = (
            f"supplemental_r{round_number:02d}_{len(selected) + 1:04d}"
        )
        candidate["name"] = candidate["name"] or candidate["temp_id"]
        selected.append(candidate)
    return selected, rejected


def _supplemental_grounding_settings(settings: dict) -> dict:
    supplemental = settings.get("supplemental_discovery", {})
    merged = dict(settings)
    merged["grounding"] = {
        **(settings.get("grounding", {}) or {}),
        **(supplemental.get("grounding", {}) or {}),
        # Duplicate supplemental boxes are reviewed by the VLM duplicate verifier.
        "collision_iou_threshold": 1.01,
        "collision_containment_threshold": 1.01,
    }
    merged["grounding_refinement"] = {
        **(settings.get("grounding_refinement", {}) or {}),
        **(supplemental.get("refinement", {}) or {}),
        "reject_duplicate_final_boxes": False,
    }
    return merged


def _ground_supplemental_candidates(candidates: list[dict], entry: dict,
                                    source_file: str, width: int, height: int,
                                    settings: dict) -> tuple[list[dict], int]:
    if not candidates:
        return [], 0
    supplemental_settings = _supplemental_grounding_settings(settings)
    grouped: dict[str, list[dict]] = {}
    for candidate in candidates:
        grouped.setdefault(
            _normalized_supplemental_label(candidate["raw_label"]), []
        ).append(candidate)
    arguments = []
    for group in grouped.values():
        arguments.append((group, entry, source_file, width, height,
                          supplemental_settings, None))
    workers = max(1, min(int(
        settings.get("supplemental_discovery", {}).get("grounding", {}).get(
            "workers", settings.get("grounding", {}).get("workers", 4)
        )
    ), len(arguments)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        grouped_results = list(pool.map(_ground_group, arguments))
    flattened = [row for group in grouped_results for row in group]
    by_id = {row["temp_id"]: row for row in flattened}
    ordered = [by_id[candidate["temp_id"]] for candidate in candidates]
    calls = sum(max((row.get("attempts", 1) for row in group), default=0)
                for group in grouped_results)
    return ordered, calls


def _refine_supplemental_candidates(ctx: PipelineContext, round_number: int,
                                    candidates: list[dict], initial_results: list[dict],
                                    entry: dict, source_file: str, width: int, height: int,
                                    settings: dict, run_dir: Path,
                                    context_candidates: list | None = None,
                                    context_results: list | None = None) -> tuple[list[dict], int]:
    if not candidates:
        return [], 0
    verification_candidates = []
    verification_results = []
    initial_by_id = {row["temp_id"]: row for row in initial_results}
    for candidate in candidates:
        normalized = dict(candidate)
        normalized["raw_label"] = _normalized_supplemental_label(candidate["raw_label"])
        verification_candidates.append(normalized)
        verification_results.append(initial_by_id[candidate["temp_id"]])
    supplemental_settings = _supplemental_grounding_settings(settings)
    stem = f"02c_supplemental_round_{round_number:02d}_refinement"
    final, calls = _run_grounding_refinement(
        ctx, verification_candidates, verification_results, entry, source_file,
        width, height, supplemental_settings, run_dir,
        artifact_stem=stem,
        image_dir_name=f"{stem}_images",
        summary_name=f"{stem}_summary.json",
        fingerprint_stage="supplemental_discovery",
        group_tag=f"supplemental_r{round_number:02d}_refine",
        context_candidates=context_candidates, context_results=context_results,
    )
    final_by_id = {row["temp_id"]: row for row in final}
    return [final_by_id[candidate["temp_id"]] for candidate in candidates], calls


def _duplicate_candidate_rank(candidate: dict, result: dict) -> tuple:
    return (
        -float(result.get("grounding_confidence") or 0),
        -float(result.get("refinement_confidence") or 0),
        -float(candidate.get("discovery_confidence") or 0),
        candidate["temp_id"],
    )


def _supplemental_duplicate_pairs(round_number: int, candidates: list[dict],
                                  results: list[dict], existing_candidates: list[dict],
                                  existing_results: list[dict], width: int, height: int,
                                  settings: dict, mode: str = "combined") -> list[dict]:
    cfg = settings.get("supplemental_discovery", {}).get(
        "duplicate_verification", {}
    ) or {}
    threshold = float(cfg.get("iou_threshold", 0.80))
    result_by_id = {row["temp_id"]: row for row in results}
    existing_result_by_id = {row["temp_id"]: row for row in existing_results}
    established_ids = {candidate["temp_id"] for candidate in existing_candidates}
    established = [(candidate, existing_result_by_id.get(candidate["temp_id"], {}))
                   for candidate in existing_candidates]
    established = sorted([(candidate, result) for candidate, result in established
                   if result.get("bbox_xyxy")], key=lambda item: item[0]["temp_id"])
    ranked = sorted(
        [candidate for candidate in candidates
         if result_by_id.get(candidate["temp_id"], {}).get("bbox_xyxy")],
        key=lambda candidate: _duplicate_candidate_rank(
            candidate, result_by_id[candidate["temp_id"]]
        ),
    )
    pairs = []
    higher_ranked: list[tuple[dict, dict]] = []
    for target in ranked:
        target_result = result_by_id[target["temp_id"]]
        references = (established if mode == "cross_round" else
                      higher_ranked if mode == "intra_round" else established + higher_ranked)
        for reference, reference_result in references:
            metrics = _bbox_similarity(
                target_result["bbox_xyxy"], reference_result["bbox_xyxy"],
                width, height,
            )
            if metrics["iou"] < threshold:
                continue
            pairs.append({
                "pair_id": f"duplicate_r{round_number:02d}_{len(pairs) + 1:04d}",
                "round": round_number,
                "target_temp_id": target["temp_id"],
                "target_name": target["name"],
                "target_label": target["raw_label"],
                "target_referring_expression": target["referring_expression"],
                "target_bbox_xyxy": target_result["bbox_xyxy"],
                "reference_temp_id": reference["temp_id"],
                "reference_name": reference["name"],
                "reference_label": reference["raw_label"],
                "reference_referring_expression": reference["referring_expression"],
                "reference_bbox_xyxy": reference_result["bbox_xyxy"],
                "reference_is_established": reference["temp_id"] in established_ids,
                "iou": metrics["iou"],
            })
        higher_ranked.append((target, target_result))
    return pairs


def _draw_duplicate_verification_batch(source_file: str, pairs: list[dict],
                                       output_path: Path, margin: float) -> str:
    with Image.open(source_file) as source:
        full = ImageOps.exif_transpose(source).convert("RGB")
    panel_width, panel_height, header_height = 640, 480, 54
    panels = []
    font = ImageFont.load_default()
    for pair in pairs:
        target_box = pair["target_bbox_xyxy"]
        reference_box = pair["reference_bbox_xyxy"]
        union = [min(target_box[0], reference_box[0]),
                 min(target_box[1], reference_box[1]),
                 max(target_box[2], reference_box[2]),
                 max(target_box[3], reference_box[3])]
        pad_x = max(12.0, (union[2] - union[0]) * margin)
        pad_y = max(12.0, (union[3] - union[1]) * margin)
        crop_box = [max(0, int(union[0] - pad_x)), max(0, int(union[1] - pad_y)),
                    min(full.width, int(union[2] + pad_x)),
                    min(full.height, int(union[3] + pad_y))]
        crop = full.crop(tuple(crop_box))
        crop_draw = ImageDraw.Draw(crop)
        line_width = max(3, round(min(crop.size) / 90))
        local_target = [target_box[0] - crop_box[0], target_box[1] - crop_box[1],
                        target_box[2] - crop_box[0], target_box[3] - crop_box[1]]
        local_reference = [reference_box[0] - crop_box[0],
                           reference_box[1] - crop_box[1],
                           reference_box[2] - crop_box[0],
                           reference_box[3] - crop_box[1]]
        crop_draw.rectangle(local_reference, outline=(40, 100, 230),
                            width=line_width + 4)
        crop_draw.rectangle(local_target, outline=(225, 35, 35), width=line_width)
        crop.thumbnail((panel_width - 12, panel_height - header_height - 12),
                       Image.Resampling.LANCZOS)
        panel = Image.new("RGB", (panel_width, panel_height), "white")
        panel_draw = ImageDraw.Draw(panel)
        title = (f"{pair['pair_id']}  IoU={pair['iou']:.3f}  "
                 f"RED TARGET: {pair['target_temp_id']} {pair['target_label']}")
        subtitle = (f"BLUE REFERENCE: {pair['reference_temp_id']} "
                    f"{pair['reference_label']}")
        panel_draw.text((6, 5), title, fill=(190, 25, 25), font=font)
        panel_draw.text((6, 25), subtitle, fill=(25, 75, 190), font=font)
        x_offset = (panel_width - crop.width) // 2
        y_offset = header_height + (panel_height - header_height - crop.height) // 2
        panel.paste(crop, (x_offset, y_offset))
        panels.append(panel)
    while len(panels) < 4:
        panel = Image.new("RGB", (panel_width, panel_height), (242, 242, 242))
        ImageDraw.Draw(panel).text((12, 12), "unused panel", fill=(120, 120, 120), font=font)
        panels.append(panel)
    canvas = Image.new("RGB", (panel_width * 2, panel_height * 2), "white")
    for index, panel in enumerate(panels[:4]):
        canvas.paste(panel, ((index % 2) * panel_width, (index // 2) * panel_height))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG")
    return hashlib.sha256(output_path.read_bytes()).hexdigest()


def _duplicate_verification_task(pairs: list[dict], width: int, height: int) -> dict:
    return {
        "task": "verify_duplicate_objects",
        "coordinate_format": "normalized_xyxy_0_1000",
        "panels": [{
            "pair_id": pair["pair_id"],
            "target": {
                "temp_id": pair["target_temp_id"], "name": pair["target_name"],
                "label": pair["target_label"],
                "referring_expression": pair["target_referring_expression"],
                "bbox_1000": _normalized_box(pair["target_bbox_xyxy"], width, height),
            },
            "reference": {
                "temp_id": pair["reference_temp_id"], "name": pair["reference_name"],
                "label": pair["reference_label"],
                "referring_expression": pair["reference_referring_expression"],
                "bbox_1000": _normalized_box(
                    pair["reference_bbox_xyxy"], width, height
                ),
                "established": pair["reference_is_established"],
            },
            "iou": round(pair["iou"], 6),
        } for pair in pairs],
    }


def _invalid_duplicate_result(pair: dict, reason: str, prompt: str,
                              attempts: int, raw_response: Any = None) -> dict:
    return {
        "pair_id": pair["pair_id"], "target_temp_id": pair["target_temp_id"],
        "reference_temp_id": pair["reference_temp_id"],
        "action": "keep", "applied_action": "keep", "duplicate_of": None,
        "confidence": None, "reason": None, "valid": False,
        "failure_reason": reason, "attempts": attempts, "prompt": prompt,
        "raw_response": raw_response, "iou": pair["iou"],
    }


def _verify_duplicate_batch(args: tuple[list[dict], dict, str, dict]) -> list[dict]:
    pairs, entry, evidence_image, settings = args
    task = _duplicate_verification_task(
        pairs, int(settings["image_width"]), int(settings["image_height"])
    )
    prompt = json.dumps(task, ensure_ascii=False, indent=2)
    cfg = settings.get("supplemental_discovery", {}).get(
        "duplicate_verification", {}
    ) or {}
    attempts = max(1, int(cfg.get("retry_count", 1)) + 1)
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            response = LLMClient(entry).chat_json(
                DUPLICATE_VERIFICATION_SYSTEM, prompt, images=[evidence_image]
            )
            rows = response.get("results")
            if not isinstance(rows, list):
                raise ValueError("duplicate verification response must contain results array")
            expected = {pair["pair_id"]: pair for pair in pairs}
            by_id: dict[str, dict] = {}
            duplicate_ids: set[str] = set()
            for row in rows:
                if not isinstance(row, dict):
                    continue
                pair_id = str(row.get("pair_id") or "")
                if pair_id not in expected:
                    continue
                if pair_id in by_id:
                    duplicate_ids.add(pair_id)
                else:
                    by_id[pair_id] = row
            parsed = []
            for pair in pairs:
                pair_id = pair["pair_id"]
                if pair_id in duplicate_ids or pair_id not in by_id:
                    reason = ("duplicate_pair_id_in_response" if pair_id in duplicate_ids
                              else "missing_pair_from_response")
                    parsed.append(_invalid_duplicate_result(
                        pair, reason, prompt, attempt, response
                    ))
                    continue
                row = by_id[pair_id]
                action = str(row.get("action") or "").strip().lower()
                target_id = str(row.get("target_temp_id") or "")
                duplicate_of = row.get("duplicate_of")
                if duplicate_of is not None:
                    duplicate_of = str(duplicate_of)
                try:
                    confidence = float(row.get("confidence", 0.5))
                except (TypeError, ValueError):
                    confidence = float("nan")
                valid = (action in {"keep", "delete"} and
                         target_id == pair["target_temp_id"] and
                         math.isfinite(confidence) and 0 <= confidence <= 1 and
                         ((action == "keep" and duplicate_of is None) or
                          (action == "delete" and
                           duplicate_of == pair["reference_temp_id"])))
                if not valid:
                    parsed.append(_invalid_duplicate_result(
                        pair, "invalid_duplicate_verification_result",
                        prompt, attempt, row,
                    ))
                    continue
                parsed.append({
                    "pair_id": pair_id, "target_temp_id": target_id,
                    "reference_temp_id": pair["reference_temp_id"],
                    "action": action, "duplicate_of": duplicate_of,
                    "confidence": confidence,
                    "reason": str(row.get("reason") or "").strip(),
                    "valid": True, "failure_reason": None,
                    "attempts": attempt, "prompt": prompt,
                    "raw_response": row, "iou": pair["iou"],
                })
            return parsed
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {str(exc)[:240]}"
    return [_invalid_duplicate_result(pair, last_error or "verification_failed",
                                      prompt, attempts)
            for pair in pairs]


def _run_duplicate_verification(round_number: int, candidates: list[dict],
                                results: list[dict], existing_candidates: list[dict],
                                existing_results: list[dict], entry: dict,
                                source_file: str, width: int, height: int,
                                settings: dict, run_dir: Path, mode: str = "combined") -> tuple[
                                    list[dict], list[dict], list[dict], int]:
    cfg = settings.get("supplemental_discovery", {}).get(
        "duplicate_verification", {}
    ) or {}
    if not bool(cfg.get("enabled", True)):
        return [], [], [], 0
    pairs = _supplemental_duplicate_pairs(
        round_number, candidates, results, existing_candidates, existing_results,
        width, height, settings, mode=mode,
    )
    for pair in pairs:
        pair["pair_id"] = mode + "_" + pair["pair_id"]
    panels_per_call = max(1, min(4, int(cfg.get("panels_per_call", 4))))
    batches = [pairs[index:index + panels_per_call]
               for index in range(0, len(pairs), panels_per_call)]
    image_dir = run_dir / "02d_duplicate_verification_images" / mode
    margin = float(cfg.get("crop_margin", 0.20))
    tasks, visualizations, arguments = [], [], []
    call_settings = {**settings, "image_width": width, "image_height": height}
    for batch_index, batch in enumerate(batches, 1):
        batch_id = f"{mode}_round_{round_number:02d}_batch_{batch_index:04d}"
        image_path = image_dir / f"{batch_id}.png"
        image_sha = _draw_duplicate_verification_batch(
            source_file, batch, image_path, margin
        )
        task = _duplicate_verification_task(batch, width, height)
        tasks.append({
            "batch_id": batch_id, **task, "system_prompt": DUPLICATE_VERIFICATION_SYSTEM,
            "user_prompt": json.dumps(task, ensure_ascii=False, indent=2),
            "evidence_image": str(image_path), "evidence_image_sha256": image_sha,
        })
        visualizations.append({
            "batch_id": batch_id, "pair_ids": [pair["pair_id"] for pair in batch],
            "path": str(image_path), "image_sha256": image_sha,
        })
        arguments.append((batch, entry, str(image_path), call_settings))
    workers = max(1, min(int(cfg.get("max_workers", 4)), len(arguments))) \
        if arguments else 1
    if arguments:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            grouped_results = list(pool.map(_verify_duplicate_batch, arguments))
    else:
        grouped_results = []
    verification = [row for group in grouped_results for row in group]
    evidence_by_pair = {
        pair_id: visualization["path"]
        for visualization in visualizations
        for pair_id in visualization["pair_ids"]
    }
    threshold = float(cfg.get("apply_confidence_threshold", 0.80))
    for row in verification:
        row["evidence_image"] = evidence_by_pair.get(row["pair_id"])
        row["applied_action"] = (
            "delete" if row["valid"] and row["action"] == "delete" and
            row["confidence"] is not None and row["confidence"] >= threshold
            else "keep"
        )
    calls = sum(max((row.get("attempts", 1) for row in group), default=0)
                for group in grouped_results)
    return verification, tasks, visualizations, calls


def _admit_supplemental_candidates(candidates: list[dict], results: list[dict],
                                   duplicate_results: list[dict]) -> tuple[
                                       list[dict], list[dict], list[dict]]:
    result_by_id = {row["temp_id"]: row for row in results}
    verification_by_target: dict[str, list[dict]] = {}
    for row in duplicate_results:
        verification_by_target.setdefault(row["target_temp_id"], []).append(row)
    accepted_ids: set[str] = set()
    decisions = []
    for candidate in candidates:
        result = result_by_id.get(candidate["temp_id"], {})
        duplicate_checks = verification_by_target.get(candidate["temp_id"], [])
        delete_checks = [row for row in duplicate_checks
                         if row.get("applied_action") == "delete"]
        if delete_checks:
            selected = max(delete_checks, key=lambda row: float(row["confidence"]))
            decisions.append({
                "temp_id": candidate["temp_id"], "decision": "delete",
                "action": "delete", "duplicate_of": selected["duplicate_of"],
                "confidence": selected["confidence"], "pair_id": selected["pair_id"],
                "reason": selected["reason"], "iou": selected["iou"],
            })
            continue
        if result.get("status") != "grounded" or not result.get("bbox_xyxy"):
            decisions.append({
                "temp_id": candidate["temp_id"], "action": "keep",
                "decision": "ambiguous" if result.get("status") == "ambiguous"
                else "grounding_failed",
                "reason": result.get("failure_reason") or "no verified bbox",
            })
            continue
        accepted_ids.add(candidate["temp_id"])
        decisions.append({
            "temp_id": candidate["temp_id"], "decision": "accepted",
            "action": "keep", "duplicate_of": None,
            "reason": ("all IoU-qualified VLM checks returned keep"
                       if duplicate_checks else "no bbox pair reached duplicate IoU threshold"),
            "verification_pair_ids": [row["pair_id"] for row in duplicate_checks],
        })
    accepted_candidates = [candidate for candidate in candidates
                           if candidate["temp_id"] in accepted_ids]
    accepted_results = [result_by_id[candidate["temp_id"]]
                        for candidate in accepted_candidates]
    decisions.sort(key=lambda row: row["temp_id"])
    return accepted_candidates, accepted_results, decisions


def deduplicate_nodes(candidates, results, *, reference_nodes=None, reference_results=None,
                      mode="intra_round", round_id, entry, source_file, width, height,
                      settings, run_dir):
    """Delete TARGET only. Intra: deterministic confidence-ranked references.

    Cross: history is immutable REFERENCE; only new candidates are TARGET.
    Missing/ambiguous localization is retained here, never interpreted as duplicate.
    Returns retained candidates/results plus complete audit, tasks and call count.
    """
    if mode not in {"intra_round", "cross_round"}:
        raise ValueError("unknown dedup mode")
    references = reference_nodes or []
    reference_results = reference_results or []
    ids = [c["temp_id"] for c in candidates]
    ref_ids = {c["temp_id"] for c in references}
    if len(ids) != len(set(ids)) or set(ids) & ref_ids:
        raise ValueError("duplicate or conflicting stable candidate IDs")
    by_id = {r["temp_id"]: r for r in results}
    if not set(ids) <= by_id.keys():
        raise ValueError("missing candidate localization result")
    if mode == "intra_round" and references:
        raise ValueError("intra_round does not accept history")
    checks, tasks, visuals, calls = _run_duplicate_verification(
        round_id, candidates, results, references, reference_results,
        entry, source_file, width, height, settings, run_dir, mode=mode)
    deleted = {}
    for row in checks:
        if row.get("applied_action") == "delete":
            tid = row["target_temp_id"]
            if tid not in deleted or row["confidence"] > deleted[tid]["confidence"]:
                deleted[tid] = row
    # Rank-directed intra edges form a DAG. Resolve chains to surviving references
    # so no deletion audit points at another deleted node.
    def canonical(tid):
        seen = set()
        while tid in deleted:
            if tid in seen:raise ValueError("cyclic duplicate decisions")
            seen.add(tid);tid = deleted[tid]["duplicate_of"]
        if tid not in set(ids) | ref_ids:raise ValueError("unknown duplicate reference")
        return tid
    audit = []
    for c in candidates:
        tid = c["temp_id"];decision = deleted.get(tid)
        audit.append({"candidate_id":tid,"discovery_round":round_id,"mode":mode,
                      "label":c["raw_label"],"bbox_xyxy":by_id[tid].get("bbox_xyxy"),
                      "dedup_status":"deleted" if decision else "kept",
                      "duplicate_of":canonical(tid) if decision else None,
                      "direct_duplicate_of":decision["duplicate_of"] if decision else None,
                      "iou":decision["iou"] if decision else None,
                      "reason":decision["reason"] if decision else "no confident delete decision",
                      "vlm_decision":decision})
    kept = [copy.deepcopy(c) for c in candidates if c["temp_id"] not in deleted]
    kept_results = [copy.deepcopy(by_id[c["temp_id"]]) for c in kept]
    payload = {"round_id":round_id,"mode":mode,"input_nodes":len(ids),
               "candidate_pairs":len(checks),"removed_nodes":len(deleted),
               "retained_nodes":len(kept),"audit":audit,"checks":checks,
               "tasks":tasks,"visualizations":visuals,"model_calls":calls}
    directory = Path(run_dir) / "dedup_rounds" / f"round_{round_id:02d}"
    _atomic_json(directory / f"{mode}.json",payload)
    directory.mkdir(parents=True,exist_ok=True)
    with (directory / f"{mode}.csv").open("w",newline="",encoding="utf-8") as stream:
        fields=["candidate_id","discovery_round","mode","label","bbox_xyxy","dedup_status",
                "duplicate_of","direct_duplicate_of","iou","reason","vlm_decision"]
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        writer.writerows([{k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v
                          for k,v in row.items()} for row in audit])
    _atomic_json(directory / f"{mode}_retained.json",{"candidates":kept,"results":kept_results})
    return kept, kept_results, payload


@register("node_first_supplemental_discovery")
def node_first_supplemental_discovery(ctx: PipelineContext) -> PipelineContext:
    rt, run_dir, started, force = _start(ctx, "supplemental_discovery")
    reused = _reuse(ctx, "supplemental_discovery", "02e_supplemental_discovery.json",
                    "supplemental_discovery", force)
    if reused:
        data = reused["data"]
        ctx.state["merged_node_candidates"] = data["merged_candidates"]
        ctx.state["merged_grounding_results"] = data["merged_grounding_results"]
        ctx.state["_last_summary"] = "supplemental_discovery: resumed cached results"
        ctx.state["_last_output"] = data
        return ctx
    # A partial/forced rerun must not retain audits for rounds no longer reached.
    import shutil
    shutil.rmtree(run_dir / "dedup_rounds", ignore_errors=True)
    primary_candidates = _ensure(ctx, "node_candidates", "01_node_candidates.json")
    primary_results = _ensure(ctx, "grounding_results", "02_grounding_results.json")
    settings = _cfg(ctx)
    cfg = settings.get("supplemental_discovery", {}) or {}
    enabled = bool(cfg.get("enabled", False))
    max_rounds = max(0, int(cfg.get("max_rounds", 1))) if enabled else 0
    merged_candidates = [dict(row) for row in primary_candidates]
    merged_results = [dict(row) for row in primary_results]
    all_tasks, all_candidates, all_results, all_decisions, round_summaries = [], [], [], [], []
    all_duplicate_tasks, all_duplicate_results, all_duplicate_visualizations = [], [], []
    sam3_summaries = []
    model_calls = 0
    call_failures = 0
    dedup_round_summaries = []
    entry, _ = _resolve_client(ctx)
    with Image.open(rt["inference_image"]) as image:
        width, height = image.size
    def dedup(current, localized, round_id, mode, history=None, history_results=None):
        nonlocal model_calls
        kept, grounded, report = deduplicate_nodes(
            current, localized, reference_nodes=history, reference_results=history_results,
            mode=mode, round_id=round_id, entry=entry, source_file=rt["inference_image"],
            width=width, height=height, settings=settings, run_dir=run_dir)
        model_calls += report["model_calls"]
        all_duplicate_results.extend(report["checks"])
        all_duplicate_tasks.extend(report["tasks"])
        all_duplicate_visualizations.extend(report["visualizations"])
        all_decisions.extend(report["audit"])
        return kept, grounded, report
    merged_candidates, merged_results, initial_dedup = dedup(
        merged_candidates, merged_results, 1, "intra_round")
    dedup_round_summaries.append({"round_id":1,"discovered":len(primary_candidates),
        "grounded":sum(bool(r.get("bbox_xyxy")) for r in primary_results),
        "sam3_nodes_at_dedup":None,"localization_phase":"after_primary_refine_before_existing_sam3_hook",
        "intra_pairs":initial_dedup["candidate_pairs"],"intra_removed":initial_dedup["removed_nodes"],
        "cross_pairs":0,"cross_removed":0,"newly_accepted":len(merged_candidates),
        "total_retained":len(merged_candidates)})
    _atomic_json(run_dir / "dedup_rounds" / "round_01" / "cumulative_nodes.json",
                 {"candidates":merged_candidates,"results":merged_results})
    if max_rounds:
        entry, _ = _resolve_client(ctx)
        with Image.open(rt["inference_image"]) as image:
            width, height = image.size
        history = (_first_discovery_history(run_dir, rt["inference_image"])
                   if cfg.get("share_first_round_history", False) else [])
        allowed_labels = _allowed_object_labels(settings)
        image_dir = run_dir / "02b_supplemental_discovery_images"
        for round_number in range(1, max_rounds + 1):
            inventory = _supplemental_inventory(
                merged_candidates, merged_results, width, height, settings
            )
            views = _draw_supplemental_views(
                rt["inference_image"], inventory, image_dir, round_number, settings
            )
            call_args, task_records = [], []
            for view in views:
                task = {
                    "task": "discover_missing_nodes", "round": round_number,
                    "view_id": view["view_id"], "view_kind": view["kind"],
                    "focus_bbox_1000": view["focus_bbox_1000"],
                    "image_roles": (["clean_full_image", "annotated_inventory"] +
                                    (["clean_focus_tile"] if view["kind"] == "tile_audit"
                                     else [])),
                    "existing_nodes": inventory,
                    **({"allowed_object_labels": allowed_labels} if allowed_labels else {}),
                }
                prompt = json.dumps(task, ensure_ascii=False, indent=2)
                task_records.append({
                    **task, "system_prompt": SUPPLEMENTAL_DISCOVERY_SYSTEM + "\n" + HISTORY_INSTRUCTIONS,
                    "conversation_history": history,
                    "user_prompt": prompt, "image_paths": view["images"],
                    "annotated_path": view.get("annotated_path"),
                    "image_sha256": view.get("image_sha256"),
                    "annotated_sha256": view.get("annotated_sha256"),
                })
                call_args.append((entry, prompt, view["images"], cfg, history))
            workers = max(1, min(int(cfg.get("max_workers", 4)), len(call_args)))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                responses = list(pool.map(_supplemental_discovery_call, call_args))
            call_records = []
            for task, response in zip(task_records, responses):
                model_calls += response["attempts"]
                call_failures += int(response["error"] is not None)
                record = {**task, **response}
                call_records.append(record)
                all_tasks.append(record)
            discovered, parse_rejections = _parse_supplemental_candidates(
                call_records, round_number, settings
            )
            all_candidates.extend(discovered)
            all_decisions.extend(parse_rejections)
            initial_results, grounding_calls = _ground_supplemental_candidates(
                discovered, entry, rt["inference_image"], width, height, settings,
            )
            model_calls += grounding_calls
            refined_results, refinement_calls = _refine_supplemental_candidates(
                ctx, round_number, discovered, initial_results,
                entry, rt["inference_image"], width, height, settings, run_dir,
                context_candidates=merged_candidates, context_results=merged_results,
            )
            model_calls += refinement_calls
            sam3_cfg = settings.get("sam3_grounding", {}) or {}
            if sam3_cfg.get("enabled", False):
                unified_results, sam3_summary = unified_sam3(
                    merged_candidates + discovered, merged_results + refined_results,
                    entry, rt["inference_image"], width, height, sam3_cfg, run_dir, round_number,
                )
                split = len(merged_results)
                merged_results, refined_results = unified_results[:split], unified_results[split:]
                if round_number == 1:
                    dedup_round_summaries[0]["sam3_after_nodes"] = len(merged_results)
                    dedup_round_summaries[0]["sam3_mask_nodes"] = sum(bool(r.get("mask_rle")) for r in merged_results)
                sam3_summaries.append(sam3_summary)
                model_calls += sam3_summary["verification_api_calls"]
            all_results.extend(refined_results)
            eligible_candidates, eligible_results, decisions = _admit_supplemental_candidates(
                discovered, refined_results, [])
            current_candidates, current_results, intra = dedup(
                eligible_candidates, eligible_results, round_number + 1, "intra_round")
            accepted_candidates, accepted_results, cross = dedup(
                current_candidates, current_results, round_number + 1, "cross_round",
                merged_candidates, merged_results)
            duplicate_results = intra["checks"] + cross["checks"]
            dedup_round_summaries.append({"round_id":round_number+1,
                "discovered":len(discovered),"grounded":sum(bool(r.get("bbox_xyxy")) for r in initial_results),
                "sam3_after_nodes":len(refined_results) if sam3_cfg.get("enabled",False) else None,
                "sam3_mask_nodes":sum(bool(r.get("mask_rle")) for r in refined_results) if sam3_cfg.get("enabled",False) else None,
                "intra_pairs":intra["candidate_pairs"],"intra_removed":intra["removed_nodes"],
                "cross_pairs":cross["candidate_pairs"],"cross_removed":cross["removed_nodes"],
                "newly_accepted":len(accepted_candidates),
                "total_retained":len(merged_candidates)+len(accepted_candidates)})
            all_decisions.extend(decisions)
            assert not {c["temp_id"] for c in merged_candidates} & {c["temp_id"] for c in accepted_candidates}
            merged_candidates.extend(accepted_candidates)
            merged_results.extend(accepted_results)
            round_summaries.append({
                "round": round_number, "view_count": len(views),
                "discovered_count": len(discovered),
                "duplicate_pair_count": len(duplicate_results),
                "duplicate_delete_count": sum(
                    row.get("applied_action") == "delete" for row in duplicate_results
                ),
                "accepted_count": len(accepted_candidates),
                "stopped_early": not accepted_candidates,
            })
            _atomic_json(run_dir / "dedup_rounds" / f"round_{round_number+1:02d}" / "cumulative_nodes.json",
                         {"candidates":merged_candidates,"results":merged_results})
            if not accepted_candidates:
                break
    if not max_rounds and settings.get("sam3_grounding", {}).get("enabled", False):
        entry, _ = _resolve_client(ctx)
        with Image.open(rt["inference_image"]) as image:
            width, height = image.size
        merged_results, sam3_summary = unified_sam3(
            merged_candidates, merged_results, entry, rt["inference_image"], width, height,
            settings["sam3_grounding"], run_dir, 0,
        )
        sam3_summaries.append(sam3_summary)
        model_calls += sam3_summary["verification_api_calls"]
        dedup_round_summaries[0]["sam3_after_nodes"] = len(merged_results)
        dedup_round_summaries[0]["sam3_mask_nodes"] = sum(bool(r.get("mask_rle")) for r in merged_results)
    accepted_count = sum(c.get("discovery_source") == "supplemental" for c in merged_candidates)
    _atomic_json(run_dir / "dedup_rounds" / "summary.json", dedup_round_summaries)
    with (run_dir / "dedup_rounds" / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = sorted({key for row in dedup_round_summaries for key in row})
        writer = csv.DictWriter(stream, fieldnames=fields);writer.writeheader();writer.writerows(dedup_round_summaries)
    if settings.get("mask_backend") == "sam2":
        from ..vision import sam2_backend, rle
        eligible = [row for row in merged_results if row.get("bbox_xyxy")]
        sam_cfg = ctx.config.get("sam2") or {}
        masks = sam2_backend.segment_boxes(
            rt["inference_image"], [row["bbox_xyxy"] for row in eligible],
            device=sam_cfg.get("device", "auto"),
            checkpoint_dir=sam_cfg.get("checkpoint_dir"))
        for row, mask in zip(eligible, masks):
            if mask is not None and mask.any():
                row["mask_rle"] = rle.encode_mask(mask)
    data = {
        "enabled": enabled, "max_rounds": max_rounds,
        "rounds": round_summaries, "dedup_rounds": dedup_round_summaries, "accepted_count": accepted_count,
        "merged_candidates": merged_candidates,
        "merged_grounding_results": merged_results,
        "sam3_grounding": {"enabled":bool(settings.get("sam3_grounding", {}).get("enabled", False)),
                           "rounds":sam3_summaries},
        "admission_decisions": all_decisions,
    }
    _jsonl(run_dir / "02b_supplemental_discovery_tasks.jsonl", all_tasks)
    _atomic_json(run_dir / "02b_supplemental_candidates.json",
                 _grounding_aux_payload(ctx, "supplemental_candidates", {
                     "candidates": all_candidates, "rounds": round_summaries,
                 }, "supplemental_discovery"))
    _atomic_json(run_dir / "02c_supplemental_grounding_results.json",
                 _grounding_aux_payload(ctx, "supplemental_grounding", all_results,
                                        "supplemental_discovery"))
    _jsonl(run_dir / "02d_duplicate_verification_tasks.jsonl", all_duplicate_tasks)
    _atomic_json(run_dir / "02d_duplicate_verification_visualization.json",
                 _grounding_aux_payload(
                     ctx, "supplemental_duplicate_visualization",
                     {"images": all_duplicate_visualizations}, "supplemental_discovery",
                 ))
    _atomic_json(run_dir / "02d_duplicate_verification_results.json",
                 _grounding_aux_payload(
                     ctx, "supplemental_duplicate_verification", all_duplicate_results,
                     "supplemental_discovery",
                 ))
    _atomic_json(run_dir / "02d_duplicate_verification_summary.json", {
        "status": "partial_success" if any(
            not row.get("valid") for row in all_duplicate_results
        ) else "success",
        "pair_count": len(all_duplicate_results),
        "batch_count": len(all_duplicate_tasks),
        "model_api_call_count": sum(
            max((row.get("attempts", 1) for row in all_duplicate_results
                 if row.get("pair_id") in {
                     panel["pair_id"] for panel in task.get("panels", [])
                 }), default=0)
            for task in all_duplicate_tasks
        ),
        "keep_count": sum(
            row.get("applied_action") == "keep" for row in all_duplicate_results
        ),
        "delete_count": sum(
            row.get("applied_action") == "delete" for row in all_duplicate_results
        ),
        "config_hash": rt["config_hash"],
    })
    _atomic_json(run_dir / "02d_node_admission_decisions.json",
                 _grounding_aux_payload(ctx, "supplemental_admission", all_decisions,
                                        "supplemental_discovery"))
    ctx.state["merged_node_candidates"] = merged_candidates
    ctx.state["merged_grounding_results"] = merged_results
    substantive_failures = call_failures + sum(
        row.get("decision") in {"grounding_failed", "rejected_invalid_discovery"}
        for row in all_decisions
    ) + sum(not row.get("valid") for row in all_duplicate_results)
    _write_stage(
        ctx, "supplemental_discovery", "02e_supplemental_discovery.json",
        "supplemental_discovery", data, len(primary_candidates), accepted_count,
        substantive_failures, started, model_calls, force,
    )
    return ctx


@register("node_first_reconciliation")
def node_first_reconciliation(ctx: PipelineContext) -> PipelineContext:
    rt, run_dir, started, force = _start(ctx, "reconciliation")
    reused = _reuse(ctx, "reconciliation", "03_reconciled_nodes.json", "reconciled_nodes", force)
    if reused:
        ctx.state["_last_summary"] = "reconciliation: resumed cached nodes"
        ctx.state["_last_output"] = reused["data"]
        return ctx
    if "merged_node_candidates" in ctx.state:
        candidates = ctx.state["merged_node_candidates"]
        grounding = ctx.state["merged_grounding_results"]
    elif (run_dir / "02e_supplemental_discovery.json").is_file():
        supplemental = _ensure(
            ctx, "supplemental_discovery", "02e_supplemental_discovery.json"
        )
        candidates = supplemental["merged_candidates"]
        grounding = supplemental["merged_grounding_results"]
    else:
        candidates = _ensure(ctx, "node_candidates", "01_node_candidates.json")
        grounding = _ensure(ctx, "grounding_results", "02_grounding_results.json")
    by_id = {g["temp_id"]: g for g in grounding}
    nodes, lineage = [], []
    for index, candidate in enumerate(candidates, 1):
        result = by_id.get(candidate["temp_id"], {})
        box = result.get("bbox_xyxy")
        state = result.get("status")
        if state not in {"grounded", "ambiguous", "ungrounded"}:
            state = "grounded" if box else "ungrounded"
        if box:
            x0, y0, x1, y1 = box
            box_xywh = [x0, y0, x1 - x0, y1 - y0]
            grounding_obj = {"type": "image_region", "bbox": box_xywh}
            if result.get("mask_rle"):
                grounding_obj["mask_rle"] = result["mask_rle"]
        else:
            box_xywh, grounding_obj = None, None
        node_id = f"n{index:03d}"
        nodes.append({
            "id": node_id, "label": candidate["raw_label"], "raw_label": candidate["raw_label"],
            "attributes": candidate["attributes"], "confidence": candidate["discovery_confidence"],
            "discovery_confidence": candidate["discovery_confidence"],
            "discovery_source": candidate.get("discovery_source", "primary"),
            "supplemental_round": candidate.get("supplemental_round"),
            "referring_expression": candidate["referring_expression"],
            "grounding": grounding_obj, "grounding_confidence": result.get("grounding_confidence"),
            "grounding_status": state, "grounding_failure_reason": result.get("failure_reason"),
            "initial_grounding_confidence": result.get("initial_grounding_confidence"),
            "grounding_refinement_action": result.get("refinement_action"),
            "grounding_refinement_status": result.get("refinement_status"),
            "grounding_refinement_confidence": result.get("refinement_confidence"),
            "grounding_refinement_issues": result.get("refinement_issues", []),
        })
        lineage.append({"source_candidates": [candidate["temp_id"]], "output_nodes": [node_id],
                        "action": "retain", "reason": "one_candidate_one_stable_instance",
                        "discovery_source": candidate.get("discovery_source", "primary"),
                        "supplemental_round": candidate.get("supplemental_round"),
                        "evidence": {"grounding_status": state,
                                     "failure_reason": result.get("failure_reason"),
                                     "initial_bbox_xyxy": result.get("initial_bbox_xyxy"),
                                     "refined_bbox_xyxy": result.get("refined_bbox_xyxy"),
                                     "refinement_action": result.get("refinement_action"),
                                     "refinement_status": result.get("refinement_status"),
                                     "sam3":result.get("sam3")}})
    data = {"nodes": nodes, "lineage": lineage}
    _atomic_json(run_dir / "03_node_lineage.json", {
        "stage": "reconciliation", "stage_version": STAGE_VERSION,
        "source_image_hash": rt["source_image_hash"], "data": lineage,
    })
    _write_stage(ctx, "reconciliation", "03_reconciled_nodes.json", "reconciled_nodes",
                 data, len(candidates), len(nodes), 0, started)
    return ctx


def _box(node: dict) -> list[float] | None:
    ground = node.get("grounding") or {}
    val = ground.get("bbox")
    if not val or len(val) != 4:
        return None
    x, y, w, h = map(float, val)
    return [x, y, x + w, y + h] if w > 0 and h > 0 else None


def _pair_metrics(a: list[float], b: list[float], width: int, height: int) -> dict:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    iy = max(0.0, min(ay1, by1) - max(ay0, by0))
    intersection = ix * iy
    area_a, area_b = (ax1 - ax0) * (ay1 - ay0), (bx1 - bx0) * (by1 - by0)
    union = area_a + area_b - intersection
    ca = ((ax0 + ax1) / 2, (ay0 + ay1) / 2)
    cb = ((bx0 + bx1) / 2, (by0 + by1) / 2)
    diagonal = max(1.0, (width * width + height * height) ** 0.5)
    distance = (((ca[0] - cb[0]) ** 2 + (ca[1] - cb[1]) ** 2) ** 0.5) / diagonal
    return {"iou": intersection / union if union else 0.0,
            "containment": intersection / min(area_a, area_b) if min(area_a, area_b) else 0.0,
            "normalized_center_distance": distance,
            "score": round((intersection / union if union else 0.0) + (1 - distance), 6)}


@register("node_first_pair_proposal")
def node_first_pair_proposal(ctx: PipelineContext) -> PipelineContext:
    rt, run_dir, started, force = _start(ctx, "pair_proposal")
    path = run_dir / "04_pair_proposals.jsonl"
    reused = _reuse(ctx, "pair_proposal", "04_pair_proposal_records.json", "pair_proposals", force)
    if reused:
        ctx.state["_last_summary"] = "pair_proposal: resumed cached proposals"
        ctx.state["_last_output"] = reused["data"]
        return ctx
    data = _ensure(ctx, "reconciled_nodes", "03_reconciled_nodes.json")
    with Image.open(rt["inference_image"]) as im:
        width, height = im.size
    nodes = [n for n in data["nodes"] if n.get("grounding_status") == "grounded" and _box(n)]
    raw = []
    for i, a in enumerate(nodes):
        for b in nodes[i + 1:]:
            box_a, box_b = _box(a), _box(b)
            metrics = _pair_metrics(box_a, box_b, width, height)
            raw.append({"pair_id": f"{Path(ctx.source_file).stem}__{a['id']}__{b['id']}",
                        "node_a": a["id"], "node_b": b["id"],
                        "bbox_a": box_a, "bbox_b": box_b, **metrics})
    max_all = int(_cfg(ctx).get("pair_proposal", {}).get("all_pairs_max_nodes", 0))
    if len(nodes) <= max_all:
        for p in raw:
            p.update(selected=True, selection_reasons=["all_pairs_small_graph"])
    else:
        settings = _cfg(ctx).get("pair_proposal", {})
        nearest_k = max(1, int(settings.get("nearest_k", 2)))
        selected: set[str] = set()
        reason_map: dict[str, list[str]] = {}
        for p in raw:
            if p["iou"] > 0 or p["containment"] > 0:
                selected.add(p["pair_id"])
                reason_map.setdefault(p["pair_id"], []).append("overlap_or_containment")
        for node in nodes:
            incident = [p for p in raw if node["id"] in (p["node_a"], p["node_b"])]
            for p in sorted(
                incident,
                key=lambda item: (item["normalized_center_distance"], item["pair_id"]),
            )[:nearest_k]:
                selected.add(p["pair_id"])
                reason_map.setdefault(p["pair_id"], []).append(f"top{nearest_k}_neighbor")
        person_k = max(1, int(settings.get("person_neighbor_k", 3)))
        for node in nodes:
            label_tokens = set(node["label"].lower().split())
            if not label_tokens.intersection({"person", "people", "man", "woman", "boy", "girl"}):
                continue
            incident = [p for p in raw if node["id"] in (p["node_a"], p["node_b"])]
            for p in sorted(
                incident,
                key=lambda item: (item["normalized_center_distance"], item["pair_id"]),
            )[:person_k]:
                selected.add(p["pair_id"])
                reason_map.setdefault(p["pair_id"], []).append("person_neighbor")
        small_area = float(settings.get("small_object_area_ratio", 0.01))
        small_k = max(1, int(settings.get("small_object_neighbor_k", 3)))
        for node in nodes:
            box = _box(node)
            if not box or ((box[2] - box[0]) * (box[3] - box[1])) / max(1, width * height) > small_area:
                continue
            incident = [p for p in raw if node["id"] in (p["node_a"], p["node_b"])]
            for p in sorted(
                incident,
                key=lambda item: (item["normalized_center_distance"], item["pair_id"]),
            )[:small_k]:
                selected.add(p["pair_id"])
                reason_map.setdefault(p["pair_id"], []).append("small_object_neighbor")
        budget_per_node = max(0.0, float(settings.get("soft_budget_per_node", 0)))
        if budget_per_node > 0:
            budget = max(len(selected), int(budget_per_node * len(nodes)))
            for p in sorted(raw, key=lambda item: (-item["score"], item["pair_id"])):
                if len(selected) >= budget:
                    break
                if p["pair_id"] not in selected:
                    selected.add(p["pair_id"])
                    reason_map.setdefault(p["pair_id"], []).append("global_score_budget")
        for p in raw:
            p["selected"] = p["pair_id"] in selected
            p["selection_reasons"] = reason_map.get(
                p["pair_id"], ["not_selected_by_pair_rules"]
            )
    _jsonl(path, raw)
    summary = {"pair_count": len(raw), "selected_count": sum(p["selected"] for p in raw),
               "skipped_count": sum(not p["selected"] for p in raw),
               "grounded_node_count": len(nodes), "all_pairs_max_nodes": max_all}
    _atomic_json(run_dir / "04_pair_proposal_summary.json", summary)
    _write_stage(ctx, "pair_proposal", "04_pair_proposal_records.json", "pair_proposals",
                 raw, len(nodes), len(raw), 0, started)
    return ctx


def _draw_pair(source: str, pair: dict, node_map: dict[str, dict], margin: float) -> Image.Image:
    with Image.open(source) as original:
        full = ImageOps.exif_transpose(original).convert("RGB")
    width, height = full.size
    font = ImageFont.load_default()
    def annotate(image: Image.Image, crop_origin=(0, 0), scale=1.0) -> None:
        draw = ImageDraw.Draw(image)
        for key, color, marker in (("node_a", (230, 40, 40), "A"), ("node_b", (30, 90, 230), "B")):
            node_id = pair[key]
            x0, y0, x1, y1 = pair["bbox_a" if key == "node_a" else "bbox_b"]
            x0, y0 = (x0 - crop_origin[0]) * scale, (y0 - crop_origin[1]) * scale
            x1, y1 = (x1 - crop_origin[0]) * scale, (y1 - crop_origin[1]) * scale
            draw.rectangle((x0, y0, x1, y1), outline=color, width=max(2, round(0.006 * min(image.size))))
            label = f"{marker} | {node_id} | {node_map[node_id]['label']}"
            left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
            text_width, text_height = right - left, bottom - top
            tx = min(max(0, x0), max(0, image.width - text_width))
            ty = y0 - text_height - 2 if y0 >= text_height + 2 else min(image.height - text_height, y0 + 2)
            ty = max(0, ty)
            draw.text((tx, ty), label, fill=color, font=font, stroke_width=1, stroke_fill="white")
    full_panel = full.copy()
    annotate(full_panel)
    xs = [*pair["bbox_a"][::2], *pair["bbox_b"][::2]]
    ys = [pair["bbox_a"][1], pair["bbox_a"][3], pair["bbox_b"][1], pair["bbox_b"][3]]
    span = max(max(xs) - min(xs), max(ys) - min(ys))
    pad = max(2, span * margin)
    x0, y0 = max(0, min(xs) - pad), max(0, min(ys) - pad)
    x1, y1 = min(width, max(xs) + pad), min(height, max(ys) + pad)
    crop = full.crop((int(x0), int(y0), max(int(x0) + 1, int(x1)), max(int(y0) + 1, int(y1))))
    annotate(crop, (x0, y0))
    target_h = max(full_panel.height, crop.height)
    if full_panel.height != target_h:
        full_panel = full_panel.resize((round(full_panel.width * target_h / full_panel.height), target_h))
    if crop.height != target_h:
        crop = crop.resize((round(crop.width * target_h / crop.height), target_h))
    canvas = Image.new("RGB", (full_panel.width + crop.width, target_h), "white")
    canvas.paste(full_panel, (0, 0))
    canvas.paste(crop, (full_panel.width, 0))
    return canvas


@register("node_first_pair_visualization")
def node_first_pair_visualization(ctx: PipelineContext) -> PipelineContext:
    rt, run_dir, started, force = _start(ctx, "pair_visualization")
    data = _ensure(ctx, "pair_proposals", "04_pair_proposal_records.json")
    nodes_data = _ensure(ctx, "reconciled_nodes", "03_reconciled_nodes.json")
    image_dir = run_dir / "05_pair_images"
    image_dir.mkdir(parents=True, exist_ok=True)
    node_map = {n["id"]: n for n in nodes_data["nodes"]}
    margin = float(_cfg(ctx).get("pair_visualization", {}).get("union_crop_margin", 0.2))
    index_rows, errors = [], []
    for pair in data:
        if not pair["selected"]:
            continue
        filename = f"{Path(ctx.source_file).stem}__{pair['node_a']}__{pair['node_b']}.png"
        path = image_dir / filename
        try:
            valid_cached = False
            if path.exists() and not force:
                try:
                    with Image.open(path) as cached:
                        cached.verify()
                    valid_cached = True
                except Exception:
                    path.unlink(missing_ok=True)
            if force or not valid_cached:
                pair_image = _draw_pair(rt["inference_image"], pair, node_map, margin)
                tmp_path = path.with_name(path.stem + f".tmp-{os.getpid()}.png")
                pair_image.save(tmp_path, format="PNG")
                os.replace(tmp_path, path)
            index_rows.append({"pair_id": pair["pair_id"], "path": str(path),
                               "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                               "bbox_a": pair["bbox_a"], "bbox_b": pair["bbox_b"],
                               "proposal_score": pair["score"],
                               "selection_reasons": pair["selection_reasons"],
                               "crop_margin": margin, "renderer_version": "v1"})
        except Exception as exc:
            errors.append({"pair_id": pair["pair_id"], "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
    _jsonl(image_dir / "index.jsonl", index_rows)
    if errors:
        _append_failures(run_dir / "failures.jsonl", errors)
    data = {"images": index_rows, "failures": errors}
    _write_stage(ctx, "pair_visualization", "05_pair_visualization.json", "pair_visualizations",
                 data, sum(p["selected"] for p in ctx.state["pair_proposals"]),
                 len(index_rows), len(errors), started)
    return ctx


def _edge_one(args: tuple[dict, dict, str, dict, dict]) -> dict:
    task, entry, labels_visible, node_a, node_b = args
    start = time.monotonic()
    pair_data = {"task_id": task["task_id"], "A": task["node_a"], "B": task["node_b"]}
    if labels_visible:
        pair_data.update(A_label=node_a["label"], B_label=node_b["label"])
    prompt = ("Predict visible relation(s) for this pair.\n"
              f"Pair: {json.dumps(pair_data, ensure_ascii=False)}\n"
              f"task_id: {task['task_id']}")
    tries = max(1, int(task.get("max_retries", 2)) + 1)
    raw_response, last_error = None, None
    attempt_history = []
    for attempt in range(1, tries + 1):
        try:
            response = LLMClient(entry, timeout=float(task.get("timeout", 60))).chat_json(
                EDGE_SYSTEM, prompt, images=[task["pair_image"]])
            raw_response = response
            attempt_history.append({"attempt": attempt, "status": "response_received"})
            if response.get("task_id") != task["task_id"]:
                raise ValueError("response task_id mismatch")
            rels = response.get("relations", [])
            if not isinstance(rels, list):
                raise ValueError("relations must be a list")
            parsed = []
            for relation in rels:
                if not isinstance(relation, dict):
                    continue
                subject = relation.get("subject")
                obj = relation.get("object")
                subject = task["node_a"] if subject == "A" else task["node_b"] if subject == "B" else subject
                obj = task["node_a"] if obj == "A" else task["node_b"] if obj == "B" else obj
                if subject not in (task["node_a"], task["node_b"]) or obj not in (task["node_a"], task["node_b"]):
                    continue
                predicate = str(relation.get("predicate") or "").strip().lower()
                if not predicate or subject == obj:
                    continue
                confidence = float(relation.get("confidence", 0.5))
                if not math.isfinite(confidence) or not 0 <= confidence <= 1:
                    continue
                parsed.append({"subject": subject, "predicate_raw": predicate,
                               "object": obj, "edge_confidence": confidence})
            return {"task_id": task["task_id"],
                    "status": "completed_positive" if parsed else "completed_negative",
                    "relations": parsed, "attempts": attempt,
                    "latency_seconds": round(time.monotonic() - start, 4),
                    "model": entry.get("name"), "provider": entry.get("provider"),
                    "prompt": prompt, "system_prompt": EDGE_SYSTEM,
                    "generation_settings": {"temperature": 0, "response_format": "json_object"},
                    "raw_response": raw_response, "attempt_history": attempt_history, "error": None}
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {str(exc)[:240]}"
            attempt_history.append({"attempt": attempt, "status": "error", "error": last_error})
            if attempt < tries:
                time.sleep(min(2 ** (attempt - 1), 4))
    return {"task_id": task["task_id"], "status": "failed", "relations": [],
            "attempts": tries, "latency_seconds": round(time.monotonic() - start, 4),
            "model": entry.get("name"), "provider": entry.get("provider"),
            "prompt": prompt, "system_prompt": EDGE_SYSTEM,
            "generation_settings": {"temperature": 0, "response_format": "json_object"},
            "raw_response": raw_response, "attempt_history": attempt_history, "error": last_error}



def _execute_relation_batches(ctx: PipelineContext, tasks: list[dict], node_map: dict,
                              entry: dict, rt: dict, run_dir: Path,
                              execution: dict) -> tuple[list[dict], list[dict], int]:
    cfg = _cfg(ctx).get("edge_prediction", {}).get("batching", {}) or {}
    with Image.open(rt["inference_image"]) as image:
        width, height = image.size
    groups = group_tasks([t for t in tasks if t.get("status") == "pending"],
                        width, height, cfg)
    results, records, jobs = [], [], []
    labels_visible = bool(_cfg(ctx).get("edge_prediction", {}).get("labels_visible", True))
    for index, group in enumerate(groups, 1):
        batch_id = f"relation_batch_{index:04d}"
        path = run_dir / "05_relation_batch_images" / f"{batch_id}.png"
        batch = {"batch_id": batch_id, "tasks": group, "api_calls": 0}
        try:
            batch.update(draw_batch(rt["inference_image"], group, node_map, cfg, path))
            for panel, task in zip(batch["panels"], group):
                task.update(batch_id=batch_id, panel_id=panel["panel_id"], batch_image=str(path))
            jobs.append((batch, entry, labels_visible, node_map))
        except Exception as exc:
            batch["error"] = f"{type(exc).__name__}: {str(exc)[:240]}"
            records.append(batch)
            results.extend({"task_id": t["task_id"], "batch_id": batch_id,
                            "status": "failed", "relations": [], "attempts": 0,
                            "error": batch["error"]} for t in group)
    _jsonl(run_dir / "06_edge_batches.jsonl", [args[0] for args in jobs] + records)
    max_in_flight = max(1, int(execution.get("max_in_flight", 12)))
    max_workers = max(1, min(int(execution.get("max_workers", 12)), max_in_flight))
    calls = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        pending = {}
        iterator = iter(jobs)
        while True:
            while len(pending) < max_in_flight:
                try:
                    args = next(iterator)
                except StopIteration:
                    break
                pending[pool.submit(predict_batch, args)] = args[0]
            if not pending:
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                batch = pending.pop(future)
                try:
                    outcome = future.result()
                    calls += outcome["api_calls"]
                    results.extend(outcome["results"])
                    records.append(outcome["record"])
                except Exception as exc:
                    error = f"{type(exc).__name__}: {str(exc)[:240]}"
                    records.append({**batch, "error": error})
                    results.extend({"task_id": t["task_id"], "batch_id": batch["batch_id"],
                                    "status": "failed", "relations": [], "attempts": 0,
                                    "error": error} for t in batch["tasks"])
    records.sort(key=lambda row: row["batch_id"])
    _jsonl(run_dir / "06_edge_batches.jsonl", records)
    return results, records, calls

def _normalize_relation(subject: str, predicate: str, obj: str,
                       node_map: dict[str, Node]) -> tuple[str, str, str, str | None]:
    """Apply small deterministic inverse/symmetry and bbox direction rules."""
    pred = " ".join(predicate.lower().strip().split())
    inverses = {"right of": ("left of", True), "to the right of": ("left of", True),
                "below": ("above", True), "under": ("above", True),
                "beneath": ("above", True)}
    if pred in inverses:
        pred, reverse = inverses[pred]
        if reverse:
            subject, obj = obj, subject
    symmetric = {"next to", "beside", "near", "overlapping", "overlap", "intersecting"}
    if pred in symmetric and obj < subject:
        subject, obj = obj, subject
    subj_node, obj_node = node_map[subject], node_map[obj]
    box_s, box_o = subj_node.grounding.bbox, obj_node.grounding.bbox
    if box_s and box_o:
        sx, sy = box_s[0] + box_s[2] / 2, box_s[1] + box_s[3] / 2
        ox, oy = box_o[0] + box_o[2] / 2, box_o[1] + box_o[3] / 2
        if pred == "left of":
            if sx > ox:
                subject, obj = obj, subject
        elif pred == "above":
            if sy > oy:
                subject, obj = obj, subject
        elif pred in {"overlap", "overlapping", "intersecting"}:
            ax0, ay0, aw, ah = box_s
            bx0, by0, bw, bh = box_o
            if min(ax0 + aw, bx0 + bw) <= max(ax0, bx0) or min(ay0 + ah, by0 + bh) <= max(ay0, by0):
                return subject, pred, obj, "bbox_geometry_disagrees"
    return subject, pred, obj, None


@register("node_first_edge_prediction")
def node_first_edge_prediction(ctx: PipelineContext) -> PipelineContext:
    rt, run_dir, started, force = _start(ctx, "edge_prediction")
    reused = _reuse(ctx, "edge_prediction", "06_edge_results.json", "edge_results", force)
    if reused:
        ctx.state["_last_summary"] = "edge_prediction: resumed cached results"
        ctx.state["_last_output"] = reused["data"]
        return ctx
    proposals = _ensure(ctx, "pair_proposals", "04_pair_proposal_records.json")
    visuals = _ensure(ctx, "pair_visualizations", "05_pair_visualization.json")
    nodes_data = _ensure(ctx, "reconciled_nodes", "03_reconciled_nodes.json")
    node_map = {n["id"]: n for n in nodes_data["nodes"]}
    edge_cfg = _cfg(ctx).get("edge_prediction", {}) or {}
    if edge_cfg.get("backend", "vlm") == "relate_anything":
        from .image_relate_anything import predict_relations
        results, stats = predict_relations(rt["inference_image"], nodes_data["nodes"], proposals,
                                           edge_cfg.get("relate_anything", {}))
        tasks = [{"task_id":r["task_id"],"status":r["status"],"backend":"relate_anything"} for r in results]
        _jsonl(run_dir / "06_edge_tasks.jsonl", tasks)
        _jsonl(run_dir / "06_edge_results.jsonl", results)
        _jsonl(run_dir / "06_edge_batches.jsonl", [])
        _atomic_json(run_dir / "06_relate_anything_summary.json", stats)
        data = {"tasks":tasks,"results":results,"batches":[],"backend":"relate_anything", "backend_summary":stats}
        _write_stage(ctx, "edge_prediction", "06_edge_results.json", "edge_results",
                     data, len(tasks), len(results), 0, started, 0)
        return ctx
    image_by_pair = {v["pair_id"]: v["path"] for v in visuals["images"]}
    settings = _cfg(ctx).get("edge_execution", {})
    tasks = []
    def priority(proposal: dict) -> tuple[int, float, str]:
        overlap_rank = 0 if proposal["iou"] > 0 or proposal["containment"] > 0 else 1
        label_a = node_map[proposal["node_a"]]["label"].lower()
        label_b = node_map[proposal["node_b"]]["label"].lower()
        person_rank = 0 if ("person" in label_a) != ("person" in label_b) else 1
        rank = overlap_rank if overlap_rank == 0 else 1 + person_rank
        return rank, -proposal["score"], proposal["pair_id"]

    for proposal in sorted(proposals, key=priority):
        if not proposal["selected"]:
            tasks.append({"task_id": proposal["pair_id"], "node_a": proposal["node_a"],
                          "node_b": proposal["node_b"], "bbox_a": proposal["bbox_a"],
                          "bbox_b": proposal["bbox_b"], "proposal_score": proposal["score"],
                          "selection_reasons": proposal["selection_reasons"],
                          "status": "skipped", "skip_reason": "pair_pruned"})
            continue
        image = image_by_pair.get(proposal["pair_id"])
        task_id = proposal["pair_id"]
        if not image or not Path(image).is_file():
            tasks.append({"task_id": task_id, "status": "failed", "relations": [],
                          "attempts": 0, "latency_seconds": 0, "model": ctx.model,
                          "raw_response": None, "error": "pair_image_missing"})
            continue
        tasks.append({"task_id": task_id, "node_a": proposal["node_a"], "node_b": proposal["node_b"],
                      "bbox_a": proposal["bbox_a"], "bbox_b": proposal["bbox_b"],
                      "pair_image": image, "selection_reasons": proposal["selection_reasons"],
                      "proposal_score": proposal["score"], "status": "pending",
                      "max_retries": settings.get("max_retries", 2),
                      "timeout": settings.get("request_timeout_seconds", 60)})
    _jsonl(run_dir / "06_edge_tasks.jsonl", tasks)
    batch_records = []
    api_calls = 0
    if tasks:
        entry = resolve_model(edge_cfg.get("model") or ctx.model, ctx.config.get("registry"))
        batching = _cfg(ctx).get("edge_prediction", {}).get("batching", {}) or {}
        if bool(batching.get("enabled", False)):
            results, batch_records, api_calls = _execute_relation_batches(
                ctx, tasks, node_map, entry, rt, run_dir, settings,
            )
        else:
            max_in_flight = max(1, int(settings.get("max_in_flight", 8)))
            max_workers = max(1, min(int(settings.get("max_workers", 4)), max_in_flight))
            work = [(task, entry, bool(_cfg(ctx).get("edge_prediction", {}).get("labels_visible", True)),
                     node_map[task["node_a"]], node_map[task["node_b"]])
                    for task in tasks if task.get("status") == "pending"]
            results = []
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                pending = {}
                iterator = iter(work)
                while True:
                    while len(pending) < max_in_flight:
                        try:
                            args = next(iterator)
                        except StopIteration:
                            break
                        future = pool.submit(_edge_one, args)
                        pending[future] = args[0]["task_id"]
                    if not pending:
                        break
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        task_id = pending.pop(future)
                        try:
                            results.append(future.result())
                        except Exception as exc:
                            results.append({"task_id": task_id, "status": "failed", "relations": [],
                                            "attempts": 0, "latency_seconds": 0, "model": ctx.model,
                                            "raw_response": None, "error": f"{type(exc).__name__}: {exc}"})
            api_calls = sum(r.get("attempts", 0) for r in results)
        results.extend({"task_id": t["task_id"], "status": t["status"], "relations": [],
                        "attempts": 0, "latency_seconds": 0, "model": ctx.model,
                        "error": t.get("error") or t.get("skip_reason")}
                       for t in tasks if t.get("status") in ("failed", "skipped"))
    else:
        results = []
    results.sort(key=lambda row: row["task_id"])
    status_by_task = {result["task_id"]: result["status"] for result in results}
    for task in tasks:
        task["status"] = status_by_task.get(task["task_id"], task.get("status", "pending"))
    _jsonl(run_dir / "06_edge_tasks.jsonl", tasks)
    _jsonl(run_dir / "06_edge_results.jsonl", results)
    _jsonl(run_dir / "06_edge_batches.jsonl", batch_records)
    data = {"tasks": tasks, "results": results, "batches": batch_records}
    failures = sum(r["status"] == "failed" for r in results)
    _write_stage(ctx, "edge_prediction", "06_edge_results.json", "edge_results",
                 data, len(tasks), len(results), failures, started,
                 api_calls)
    return ctx


def _single_direction_edges(edges: list[dict]) -> tuple[list[dict], list[dict]]:
    """Keep all predicates in the strongest direction of each unordered pair.

    Rank directions by their highest edge confidence. Exact ties use endpoint
    IDs for deterministic selection, independently of input ordering.
    """
    directions: dict[tuple[str, str], dict[tuple[str, str], float]] = {}
    for edge in edges:
        direction = edge["subject"], edge["object"]
        pair = tuple(sorted(direction))
        scores = directions.setdefault(pair, {})
        scores[direction] = max(scores.get(direction, -1.0), edge["confidence"])
    winners = {pair: min(scores, key=lambda direction: (-scores[direction], direction))
               for pair, scores in directions.items()}
    kept, rejected = [], []
    for edge in edges:
        direction = edge["subject"], edge["object"]
        pair = tuple(sorted(direction))
        winner = winners[pair]
        if direction == winner:
            kept.append(edge)
        else:
            rejected.append({
                "task_id": edge["evidence"]["task_id"],
                "before": {key: edge[key] for key in ("subject", "predicate", "object")},
                "after": None, "action": "remove",
                "reason": "opposite_direction_conflict",
                "edge_id": edge["id"], "confidence": edge["confidence"],
                "kept_direction": {"subject": winner[0], "object": winner[1]},
                "kept_direction_max_confidence": directions[pair][winner],
            })
    return kept, rejected


@register("node_first_edge_validation")
def node_first_edge_validation(ctx: PipelineContext) -> PipelineContext:
    rt, run_dir, started, force = _start(ctx, "edge_validation")
    reused = _reuse(ctx, "edge_validation", "07_validated_edges.json", "validated_edges", force)
    if reused:
        ctx.state["_last_summary"] = "edge_validation: resumed cached edges"
        ctx.state["_last_output"] = reused["data"]
        return ctx
    nodes_data = _ensure(ctx, "reconciled_nodes", "03_reconciled_nodes.json")
    result_data = _ensure(ctx, "edge_results", "06_edge_results.json")
    nodes = [Node.model_validate(item) for item in nodes_data["nodes"]]
    node_map = {node.id: node for node in nodes}
    node_ids = set(node_map)
    proposal_data = _ensure(ctx, "pair_proposals", "04_pair_proposal_records.json")
    proposal_scores = {p["pair_id"]: p["score"] for p in proposal_data}
    edges_by_key: dict[tuple[str, str, str], dict] = {}
    invalid, validation_diff = [], []
    for result in result_data["results"]:
        if result["status"] != "completed_positive":
            continue
        for relation in result["relations"]:
            subject, obj = relation["subject"], relation["object"]
            raw_predicate = relation["predicate_raw"]
            before = {"subject": subject, "predicate": raw_predicate, "object": obj}
            if subject not in node_ids or obj not in node_ids or subject == obj:
                invalid.append({"task_id": result["task_id"], "relation": relation,
                                "reason": "invalid_endpoint_or_self_edge"})
                validation_diff.append({"task_id": result["task_id"], "before": before,
                                        "after": None, "action": "remove",
                                        "reason": "invalid_endpoint_or_self_edge"})
                continue
            if result_data.get("backend") == "relate_anything":
                predicate, reject_reason = " ".join(raw_predicate.lower().strip().split()), None
            else:
                subject, predicate, obj, reject_reason = _normalize_relation(subject, raw_predicate, obj, node_map)
            if reject_reason:
                validation_diff.append({"task_id": result["task_id"], "before": before,
                                        "after": None, "action": "remove", "reason": reject_reason})
                continue
            key = subject, predicate, obj
            after = {"subject": subject, "predicate": predicate, "object": obj}
            if key in edges_by_key:
                validation_diff.append({"task_id": result["task_id"], "before": before,
                                        "after": after, "action": "deduplicate",
                                        "reason": "duplicate_normalized_edge"})
                continue
            edge_id = f"e{len(edges_by_key) + 1:04d}"
            edges_by_key[key] = {"id": edge_id, "subject": subject, "predicate": predicate,
                                 "raw_predicate": raw_predicate, "object": obj,
                                 "confidence": relation["edge_confidence"],
                                 "evidence": {"task_id": result["task_id"],
                                              "pair_proposal_score": proposal_scores.get(result["task_id"])}}
            validation_diff.append({"task_id": result["task_id"], "before": before,
                                    "after": after,
                                    "action": "rewrite" if before != after else "keep",
                                    "reason": "inverse_symmetric_or_bbox_rule" if before != after else "valid"})
    edges = [edges_by_key[key] for key in sorted(edges_by_key)]
    direction_rejections = []
    if result_data.get("backend") != "relate_anything":
        edges, direction_rejections = _single_direction_edges(edges)
        validation_diff.extend(direction_rejections)
    data = {"edges": edges, "invalid": invalid, "validation_diff": validation_diff,
            "direction_rejections": direction_rejections}
    _jsonl(run_dir / "07_validated_edges.jsonl", edges)
    _jsonl(run_dir / "07_edge_validation_diff.jsonl", validation_diff)
    _atomic_json(run_dir / "07_edge_validation_summary.json", {
        "input_relations": sum(len(r["relations"]) for r in result_data["results"]),
        "output_edges": len(edges), "removed": invalid,
        "geometry_rejected_count": sum(row["action"] == "remove" and
                                       row["reason"] != "opposite_direction_conflict"
                                       for row in validation_diff),
        "direction_rejected_count": len(direction_rejections),
        "deduplicated_count": sum(row["action"] == "deduplicate" for row in validation_diff),
    })
    _write_stage(ctx, "edge_validation", "07_validated_edges.json", "validated_edges",
                 data, sum(len(r["relations"]) for r in result_data["results"]),
                 len(edges), len(invalid), started)
    return ctx


FINE_NAMING_SYSTEM = """You name already localized object instances. Each numbered panel is a crop of the image in which one instance is marked by a red box; the panel caption gives its number, node id and current class label. For every requested node, look only at the instance inside its red box and return a more specific name for that exact instance, judged from its visible appearance, for example "office chair", "round wooden table" or "wall-mounted lamp". The name must remain a kind of the given class and be 1-4 words, lowercase. Do not describe surrounding objects, relations or actions, and do not guess details that are not visible. If no more specific name is visually supported, return the class label unchanged. Return every requested node_id exactly once as strict JSON: {"results":[{"node_id":"n001","fine_label":"..."}]}."""


def _fine_naming_settings(ctx: PipelineContext) -> dict:
    cfg = _cfg(ctx).get("fine_naming") or {}
    return {"enabled": bool(cfg.get("enabled", True)),
            "panels_per_call": max(1, min(12, int(cfg.get("panels_per_call", 8)))),
            "crop_margin": float(cfg.get("crop_margin", 0.35)),
            "panel_size": max(96, int(cfg.get("panel_size", 320))),
            "retry_count": max(0, int(cfg.get("retry_count", 1))),
            "max_workers": max(1, int(cfg.get("max_workers", 8)))}


def _draw_fine_naming_batch(source: str, nodes: list[dict], settings: dict, path: Path) -> None:
    """Numbered grid; each panel = context crop around one node with its final box in red."""
    with Image.open(source) as original:
        full = ImageOps.exif_transpose(original).convert("RGB")
    width, height = full.size
    size, font = settings["panel_size"], ImageFont.load_default()
    panels = []
    for index, node in enumerate(nodes, 1):
        x, y, w, h = node["grounding"]["bbox"]
        pad = max(8.0, max(w, h) * settings["crop_margin"])
        x0, y0 = max(0, int(x - pad)), max(0, int(y - pad))
        x1, y1 = min(width, int(math.ceil(x + w + pad))), min(height, int(math.ceil(y + h + pad)))
        crop = full.crop((x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)))
        scale = size / max(crop.width, crop.height)
        crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))))
        draw = ImageDraw.Draw(crop)
        draw.rectangle(((x - x0) * scale, (y - y0) * scale, (x + w - x0) * scale, (y + h - y0) * scale),
                       outline=(230, 40, 40), width=3)
        panel = Image.new("RGB", (size, size + 18), "white")
        panel.paste(crop, ((size - crop.width) // 2, 18 + (size - crop.height) // 2))
        ImageDraw.Draw(panel).text((4, 3), f"{index} | {node['id']} | {node['label']}", fill=(0, 0, 0), font=font)
        panels.append(panel)
    columns = min(4, len(panels))
    rows = math.ceil(len(panels) / columns)
    canvas = Image.new("RGB", (columns * (size + 6), rows * (size + 24)), (200, 200, 200))
    for index, panel in enumerate(panels):
        canvas.paste(panel, ((index % columns) * (size + 6), (index // columns) * (size + 24)))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, format="PNG")


def _fine_naming_call(args: tuple[list[dict], dict, str, dict]) -> dict:
    nodes, entry, image_path, settings = args
    prompt = json.dumps({"task": "name_instances",
                         "nodes": [{"panel": i, "node_id": n["id"], "label": n["label"]}
                                   for i, n in enumerate(nodes, 1)]}, ensure_ascii=False, indent=2)
    wanted, error, attempts = {n["id"] for n in nodes}, None, 0
    for attempts in range(1, settings["retry_count"] + 2):
        try:
            response = LLMClient(entry, timeout=60).chat_json(FINE_NAMING_SYSTEM, prompt, images=[image_path])
            names = {}
            for row in response.get("results") or []:
                node_id = str(row.get("node_id", "")).strip()
                fine = " ".join(str(row.get("fine_label") or "").strip().casefold().split())
                if node_id in wanted and fine and len(fine.split()) <= 6:
                    names[node_id] = fine
            return {"names": names, "attempts": attempts, "error": None, "prompt": prompt}
        except Exception as exc:
            error = f"{type(exc).__name__}: {str(exc)[:240]}"
    return {"names": {}, "attempts": attempts, "error": error, "prompt": prompt}


def _apply_fine_naming(ctx: PipelineContext, rt: dict, run_dir: Path, nodes: list[dict]) -> tuple[list[dict], int]:
    """Post-grounding fine naming: raw_label gets a specific name judged from each node's
    final box, so same-class instances can never swap names. label is left untouched."""
    settings = _fine_naming_settings(ctx)
    targets = [n for n in nodes if n.get("grounding") and n["grounding"].get("bbox")
               and n.get("grounding_status") != "ungrounded"]
    if not settings["enabled"] or not targets:
        return nodes, 0
    key = hashlib.sha256(json.dumps({
        "system": FINE_NAMING_SYSTEM, "settings": settings, "model": ctx.model,
        "nodes": [[n["id"], n["label"], n["grounding"]["bbox"]] for n in targets]},
        sort_keys=True).encode()).hexdigest()
    cache_path = run_dir / "08a_fine_naming.json"
    cached = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {}
    calls = 0
    if cached.get("key") == key:
        names = cached["names"]
    else:
        entry, _ = _resolve_client(ctx)
        step = settings["panels_per_call"]
        jobs = []
        for index in range(0, len(targets), step):
            group = targets[index:index + step]
            path = run_dir / "08a_fine_naming_images" / f"naming_batch_{index // step + 1:03d}.png"
            _draw_fine_naming_batch(rt["inference_image"], group, settings, path)
            jobs.append((group, entry, str(path), settings))
        with ThreadPoolExecutor(max_workers=min(settings["max_workers"], len(jobs))) as pool:
            outcomes = list(pool.map(_fine_naming_call, jobs))
        names = {k: v for o in outcomes for k, v in o["names"].items()}
        calls = sum(o["attempts"] for o in outcomes)
        _atomic_json(cache_path, {"key": key, "names": names, "batches": [
            {"image": job[2], "node_ids": [n["id"] for n in job[0]], **{k: o[k] for k in ("attempts", "error", "prompt")}}
            for job, o in zip(jobs, outcomes)]})
    out = []
    for node in nodes:
        fine = names.get(node["id"])
        out.append({**node, "raw_label": fine} if fine else node)
    return out, calls


@register("node_first_graph_assembly")
def node_first_graph_assembly(ctx: PipelineContext) -> PipelineContext:
    rt, run_dir, started, force = _start(ctx, "graph_assembly")
    nodes_data = _ensure(ctx, "reconciled_nodes", "03_reconciled_nodes.json")
    validated_data = _ensure(ctx, "validated_edges", "07_validated_edges.json")
    result_data = _ensure(ctx, "edge_results", "06_edge_results.json")
    named_nodes, naming_calls = _apply_fine_naming(ctx, rt, run_dir, nodes_data["nodes"])
    nodes = [Node.model_validate(item) for item in named_nodes]
    edges = [Edge.model_validate(item) for item in validated_data["edges"]]
    graph = SceneGraph(meta=Meta(modality="image", source_file=ctx.source_file,
                                 pipeline=[step.op for step in ctx.steps], model=ctx.model),
                       nodes=nodes, edges=edges)
    ctx.graph = graph
    proposals = _ensure(ctx, "pair_proposals", "04_pair_proposal_records.json")
    failed_tasks = sum(r["status"] == "failed" for r in result_data["results"])
    skipped_tasks = sum(r["status"] == "skipped" for r in result_data["results"])
    _atomic_json(run_dir / "08_pipeline_summary.json", {
        "pipeline_mode": "node_first_pairwise", "node_count": len(nodes),
        "grounded_nodes": sum(n.grounding_status == "grounded" for n in nodes),
        "ungrounded_nodes": sum(n.grounding_status == "ungrounded" for n in nodes),
        "edge_count": len(edges),
        "pair_count": len(proposals),
        "selected_pair_count": sum(p["selected"] for p in proposals),
        "failed_edge_tasks": failed_tasks, "skipped_edge_tasks": skipped_tasks,
        "completed_negative_tasks": sum(r["status"] == "completed_negative" for r in result_data["results"]),
        "run_dir": str(run_dir),
    })
    _append_failures(run_dir / "failures.jsonl",
                     [r for r in result_data["results"] if r["status"] == "failed"]
                     + validated_data["invalid"])
    _write_stage(ctx, "graph_assembly", "08_scene_graph.json", "assembled_graph",
                 graph.model_dump(mode="json", exclude_none=True), len(nodes), len(edges), 0, started,
                 model_calls=naming_calls)
    stage_summaries = {}
    for stage in [step.id for step in ctx.steps]:
        path = run_dir / f"{stage}_summary.json"
        if path.is_file():
            stage_summaries[stage] = json.loads(path.read_text(encoding="utf-8"))
    _atomic_json(run_dir / "timing.json", {
        "stages": {name: summary.get("wall_time_seconds", 0)
                   for name, summary in stage_summaries.items()},
        "stage_wall_time_sum_seconds": round(sum(
            summary.get("wall_time_seconds", 0) for summary in stage_summaries.values()), 4),
    })
    return ctx
