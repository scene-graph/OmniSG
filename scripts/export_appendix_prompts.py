#!/usr/bin/env python3
"""Export the VLM prompts used in the paper (appendix C.7) verbatim from the source code.

Prompts are read with ``ast`` from the module-level string constants, so the
package (and its heavy dependencies) is never imported. User messages that are
built inside functions are given as templates; ``{...}`` marks a runtime value
and ``<json>`` a JSON payload that the code serializes at call time.

Optionally ``--check-logs DIR [DIR ...]`` scans run directories for the
``system_prompt`` values recorded at call time and reports any recorded system
prompt that does not match an exported one (i.e. code drift since the run).

Usage:
  python scripts/export_appendix_prompts.py -o docs/reports/appendix_c7_prompts.md \
      [--check-logs outputs/paper_eval_20261107/image/node_first_sam3_textonly/runs ...]
"""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPS = ROOT / "omnisg" / "operators"


def module_strings(path: Path) -> dict[str, object]:
    """Evaluate module-level string constants (literals, +, +=, dict of strings)."""
    env: dict[str, object] = {}

    def value(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Name) and node.id in env:
            return env[node.id]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left, right = value(node.left), value(node.right)
            if isinstance(left, str) and isinstance(right, str):
                return left + right
        if isinstance(node, ast.Dict):
            keys = [value(k) for k in node.keys]
            vals = [value(v) for v in node.values]
            if all(isinstance(x, str) for x in keys + vals):
                return dict(zip(keys, vals))
        return None

    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            v = value(node.value)
            if v is not None:
                env[node.targets[0].id] = v
        elif (isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Add)
              and isinstance(node.target, ast.Name) and node.target.id in env):
            v = value(node.value)
            if isinstance(v, str) and isinstance(env[node.target.id], str):
                env[node.target.id] += v
    return env


def S(module: str, name: str) -> str:
    env = module_strings(OPS / f"{module}.py")
    if name not in env:
        raise KeyError(f"{module}.{name} not found")
    return env[name]


def target_system(n_context: int) -> str:
    """Mirror of pc_dual_discovery.target_system (same string surgery)."""
    full, intro = S("pc_dual_discovery", "TARGET_SYSTEM"), S("pc_dual_discovery", "_TARGET_INTRO")
    assert full.startswith(intro)
    if n_context == 4:
        return full
    if n_context == 0:
        head = ("Inspect one TARGET image, a rendered view of a 3D scene. Return only\n"
                "independently localizable physical instances directly visible in the TARGET.\n")
    else:
        head = (f"Inspect one TARGET image with {n_context} AUXILIARY views of the same\n"
                f"3D scene. The first {n_context} images are auxiliary context views; the last\n"
                "image is the TARGET. Auxiliary images only help interpret shape, layout and\n"
                "occlusion. Return only independently localizable physical instances directly\n"
                "visible in the TARGET. Never return an instance visible only in auxiliary views.\n")
    return head + full[len(intro):]


def logged_system_prompt(path: str) -> str:
    """The single distinct system_prompt recorded in a run log (.json or .jsonl)."""
    text = Path(path).read_text(encoding="utf-8")
    rows = ([json.loads(line) for line in text.splitlines() if line.strip()]
            if path.endswith(".jsonl") else [json.loads(text)])
    found: set[str] = set()

    def walk(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == "system_prompt" and isinstance(v, str):
                    found.add(v)
                else:
                    walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)
    for row in rows:
        walk(row)
    if len(found) != 1:
        raise ValueError(f"{path}: expected one distinct system_prompt, found {len(found)}")
    return found.pop()


def build(relation_log: str | None = None) -> list[dict]:
    """Sections -> prompts. kind: system | user | template | note."""
    inf = "image_node_first"
    vocab_note = ("Only when a closed object vocabulary is configured (not used in the paper runs): "
                  "appended after the user message, followed by {\"allowed_object_labels\": [...]}.")
    sections = [
        {"title": "Image: node discovery", "items": [
            ("system", "DISCOVERY_SYSTEM", S(inf, "DISCOVERY_SYSTEM")),
            ("user", "DISCOVERY_USER", S(inf, "DISCOVERY_USER")),
            ("note", "VOCABULARY_INSTRUCTIONS", vocab_note + "\n\n" + S(inf, "VOCABULARY_INSTRUCTIONS")),
        ]},
        {"title": "Image: joint grounding (same-class group)", "items": [
            ("system", "GROUND_GROUP_SYSTEM", S(inf, "GROUND_GROUP_SYSTEM")),
            ("template", "user message",
             "Jointly locate these distinct same-class entity instances.\n\n"
             "Targets:\n<json: [{temp_id, name, label, referring_expression, attributes}, ...]>\n\n"
             "[only when retrying after a collision:]\n"
             "The following previous boxes were rejected because they described the same physical "
             "instance. Re-evaluate the targets and return distinct boxes:\n<json>\n\n"
             "[only when other same-class boxes are already assigned:]\n"
             "These boxes are already assigned to other same-class instances. Do not reuse them for "
             "the requested targets:\n<json>\n\n"
             "Return one result for every target temp_id. Use found=false when the description does "
             "not uniquely identify a separate visible instance."),
            ("system", "GROUND_SYSTEM (single instance of a class)", S(inf, "GROUND_SYSTEM")),
            ("template", "user message (single)",
             "Locate this entity in the image.\nEntity: {name}\nEntity class: {label}\n"
             "Referring expression: {referring_expression}\nAttributes: {attributes}"),
        ]},
        {"title": "Image: grounding refinement", "items": [
            ("system", "GROUND_REFINEMENT_SYSTEM", S(inf, "GROUND_REFINEMENT_SYSTEM")),
            ("system", "SMALL_REFINEMENT_SYSTEM (small-object path)", S(inf, "SMALL_REFINEMENT_SYSTEM")),
            ("template", "user message", "<json: refinement task (group_id, coordinate_format, targets "
             "with temp_id / label / referring_expression / attributes / initial_bbox_1000 / frozen)>"),
        ]},
        {"title": "Image: supplemental discovery", "items": [
            ("system", "SUPPLEMENTAL_DISCOVERY_SYSTEM + \"\\n\" + HISTORY_INSTRUCTIONS",
             S(inf, "SUPPLEMENTAL_DISCOVERY_SYSTEM") + "\n" + S(inf, "HISTORY_INSTRUCTIONS")),
            ("template", "user message", "<json: view (full image or 2x2 tile, focus_bbox_1000) + "
             "existing_nodes inventory>; the first-round discovery conversation is prepended as history"),
        ]},
        {"title": "Image: SAM3 verification", "items": [
            ("system", "SAM3_VERIFY_SYSTEM", S("image_node_sam3", "SAM3_VERIFY_SYSTEM")),
            ("template", "user message",
             "<json: {image_roles: [clean_original, numbered_crop_panels], targets: [...], original_size}>\n"
             "Only return these unresolved IDs: <json list of temp_id>"),
        ]},
        {"title": "Image: duplicate verification", "items": [
            ("system", "DUPLICATE_VERIFICATION_SYSTEM", S(inf, "DUPLICATE_VERIFICATION_SYSTEM")),
            ("template", "user message", "<json: duplicate pairs (pair_id, target / reference temp_id, "
             "label, referring_expression, bbox)>"),
        ]},
        {"title": "Image: relation prediction (also used for point-cloud relation panels)", "items": (
            [("system", "EDGE_BATCH_SYSTEM as recorded in the paper runs (" + relation_log + ")",
              logged_system_prompt(relation_log))] if relation_log else []) + (
            [("note", "current code differs",
              "The working-tree code has a newer RELATION_EVIDENCE_GUIDANCE (spatial relations encouraged "
              "instead of discouraged). It was NOT used for the paper runs; shown for reference only.")]
            if relation_log and logged_system_prompt(relation_log) != S("image_relation_batch", "EDGE_BATCH_SYSTEM")
            else []) + [
            ("system", "EDGE_BATCH_SYSTEM in the current code" if relation_log else
             "EDGE_BATCH_SYSTEM (= batch instructions + RELATION_EVIDENCE_GUIDANCE)",
             S("image_relation_batch", "EDGE_BATCH_SYSTEM")),
            ("template", "user message", "<json: {task: predict_relation_batch, batch_id, pairs: "
             "[{pair_id, panel_id, A, B, A_label, B_label}, ...]}>"),
        ]},
        {"title": "Video: relation-change arbitration", "items": [
            ("system", "ARBITRATE_SYSTEM", S("video_temporal", "ARBITRATE_SYSTEM")),
            ("template", "ARBITRATE_USER", S("video_temporal", "ARBITRATE_USER")),
        ]},
        {"title": "Point cloud: round-1 discovery (overview, ceiling-up and top-down views)", "items": [
            ("note", "prompt", "Round 1 reuses the image node-discovery prompt (DISCOVERY_SYSTEM / "
             "DISCOVERY_USER above) on each rendered view. For the two extra views, the user "
             "message is DISCOVERY_USER + \"\\nView context: \" + the text below."),
            ("user", "VIEW_CONTEXT['ceiling_up']", S("pc_dual_discovery", "VIEW_CONTEXT")["ceiling_up"]),
            ("user", "VIEW_CONTEXT['top_down']", S("pc_dual_discovery", "VIEW_CONTEXT")["top_down"]),
        ]},
        {"title": "Point cloud: target-view discovery", "items": [
            ("system", "round 2 (close-up 0.3D views, no auxiliary images): target_system(0)",
             target_system(0)),
            ("system", "round 3 (detail views, close-up views as auxiliary images): target_system(4) "
             "= TARGET_SYSTEM; with n < 4 valid close-up views the intro reads 'n AUXILIARY views'",
             target_system(4)),
            ("template", "user message",
             "<json: {task: target_only_supplemental_discovery, target_view_id, existing_nodes "
             "(unverified inventory), inventory_policy: \"unverified observations; allow clearer "
             "additional observations and same-class new instances\", image_order}>"),
        ]},
        {"title": "Point cloud: fusion verification", "items": [
            ("system", "_MERGE_SYSTEM", S("pc_node_first", "_MERGE_SYSTEM")),
            ("template", "user message",
             "Decide each pair. Each row has four panels, from left to right: candidate_a bbox only, "
             "candidate_a bbox with cyan SAM3 mask, candidate_b bbox only, candidate_b bbox with cyan "
             "SAM3 mask. The mask is the source SAM3 mask; multiple 3D fragments can share one source "
             "mask. 3D evidence:\n<json: [{pair_id, candidate_a, candidate_b, point_overlap, "
             "bbox3d_iou, normalized_center_distance, ...}]>"),
        ]},
        {"title": "Point cloud: relation prediction", "items": [
            ("note", "prompt", "Same system prompt and user-message format as the image relation "
             "prediction (EDGE_BATCH_SYSTEM above), on 1536x640 pair panels, 6 pairs per call."),
        ]},
        {"title": "Baseline: Direct (image)", "items": [
            ("system", "SYSTEM_PROMPT", S("image_direct", "SYSTEM_PROMPT")),
            ("user", "USER_PROMPT", S("image_direct", "USER_PROMPT")),
        ]},
        {"title": "Baseline: Direct (video)", "items": [
            ("system", "SYSTEM_PROMPT", S("video_direct", "SYSTEM_PROMPT")),
            ("template", "user message",
             "Parse this video into a scene graph with a bounding box for every object in every keyframe "
             "where it is visible. The {N} images are the keyframes in temporal order:\n"
             "- image 1 = keyframe {index} at t={time:.1f} s\n...\nRespond with JSON only."),
        ]},
        {"title": "Baseline: Direct (point cloud)", "items": [
            ("system", "SYSTEM_PROMPT", S("pc_direct", "SYSTEM_PROMPT")),
            ("template", "user message",
             "Parse this 3D scene into a scene graph with a bounding box for every object in every view "
             "where it is visible. The {N} images are rendered views of the same scene:\n"
             "- image 1 = view 0 ({view_name})\n...\nRespond with JSON only."),
        ]},
        {"title": "Baseline: Triple-First, step 1 (triplet generation)", "items": [
            ("system", "SYSTEM_PROMPT", S("image_vlm", "SYSTEM_PROMPT")),
            ("user", "USER_PROMPT", S("image_vlm", "USER_PROMPT")),
        ]},
        {"title": "Baseline: Triple-First, step 3 (per-object grounding; VLM variant only)", "items": [
            ("system", "SYSTEM_PROMPT", S("image_ground", "SYSTEM_PROMPT")),
            ("template", "USER_TEMPLATE", S("image_ground", "USER_TEMPLATE")),
        ]},
        {"title": "Baseline: Triple-First, step 4 (per-relation refinement on the zoomed union crop)", "items": [
            ("system", "PAIR_SYSTEM_PROMPT", S("image_refine", "PAIR_SYSTEM_PROMPT")),
            ("template", "PAIR_USER_TEMPLATE", S("image_refine", "PAIR_USER_TEMPLATE")),
        ]},
    ]
    return sections


def fence(text: str) -> str:
    ticks = "````" if "```" in text else "```"
    return f"{ticks}text\n{text}\n{ticks}"


def render(sections: list[dict], commit: str) -> str:
    out = ["# Appendix C.7 — VLM prompts (verbatim from code)", "",
           f"Exported by `scripts/export_appendix_prompts.py` from commit `{commit}` plus the working tree. "
           "System prompts and fixed user messages are verbatim. In templates, `{...}` is a runtime value "
           "and `<json: ...>` a JSON payload serialized by the code.", ""]
    for i, section in enumerate(sections, 1):
        out += [f"## {i}. {section['title']}", ""]
        for kind, name, text in section["items"]:
            label = {"system": "System", "user": "User", "template": "User (template)", "note": "Note"}[kind]
            out.append(f"**{label}** — `{name}`" if kind != "note" else f"**Note** ({name})")
            out.append("")
            out.append(fence(text) if kind != "note" else text)
            out.append("")
    return "\n".join(out)


def check_logs(dirs: list[str], exported: set[str]) -> dict:
    """Every recorded system_prompt must equal an exported system prompt."""
    seen: dict[str, dict] = {}

    def walk(obj, path):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == "system_prompt" and isinstance(v, str):
                    row = seen.setdefault(v, {"count": 0, "example": str(path)})
                    row["count"] += 1
                else:
                    walk(v, path)
        elif isinstance(obj, list):
            for v in obj:
                walk(v, path)

    files = 0
    for d in dirs:
        for dirpath, _, names in os.walk(d, followlinks=True):
            for n in names:
                if not n.endswith((".json", ".jsonl")):
                    continue
                p = Path(dirpath) / n
                try:
                    text = p.read_text(encoding="utf-8")
                except OSError:
                    continue
                if "system_prompt" not in text:
                    continue
                try:
                    rows = ([json.loads(line) for line in text.splitlines() if line.strip()]
                            if n.endswith(".jsonl") else [json.loads(text)])
                except ValueError:
                    continue
                files += 1
                for data in rows:
                    walk(data, p)
    unmatched = {k: v for k, v in seen.items() if k not in exported}
    return {"files_scanned": files, "distinct_system_prompts": len(seen),
            "matched": len(seen) - len(unmatched),
            "unmatched": [{"count": v["count"], "example_file": v["example"], "prompt_head": k[:200]}
                          for k, v in unmatched.items()]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--check-logs", nargs="*", default=[])
    ap.add_argument("--relation-log", help="run log whose recorded relation system_prompt is exported "
                    "as the paper version (e.g. a 06_edge_results.jsonl of an eval run)")
    args = ap.parse_args()
    import subprocess
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip() or "unknown"
    sections = build(args.relation_log)
    Path(args.output).write_text(render(sections, commit), encoding="utf-8")
    print(f"wrote {args.output}")
    if args.check_logs:
        exported = {t for s in sections for k, _, t in s["items"] if k == "system"}
        exported.add(S("image_relation_batch", "EDGE_BATCH_SYSTEM"))
        exported.add(S("image_node_first", "DISCOVERY_SYSTEM"))
        exported.add(target_system(1)); exported.add(target_system(2)); exported.add(target_system(3))
        report = check_logs(args.check_logs, exported)
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
