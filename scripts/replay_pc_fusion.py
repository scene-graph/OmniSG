#!/usr/bin/env python
"""Replay point-cloud node-first 3D fusion offline from a finished run.

Reuses the run's back-projected SAM3 candidates and its cached fusion VLM
decisions (no SAM3 / no new VLM calls), so only the fusion rules change.

  python scripts/replay_pc_fusion.py RUN_DIR OUT_DIR --mode strict|relaxed|exempt \
      [--labels none|rule|vlm] [--model gpt-5.6-luna]

--labels maps every candidate label onto a scene-level concept table before
fusion (original label kept as observed_label):
  rule = deterministic: plural/synonym table + head-noun rule (a multi-word
         label maps to its last word when that word is itself a scene label);
  vlm  = one text-only VLM call per scene builds the concept table (cached in
         OUT_DIR/label_map.json; reused if present).
Normalisation can only turn ambiguous pairs into automatic merges, so the run's
cached fusion VLM decisions still cover every remaining ambiguous pair.

RUN_DIR is the run folder containing config.json and 3d/node_first/.
Output: OUT_DIR/node_first/{final_instances.json,final_instances.npz,fusion_pairs.json}
and OUT_DIR/replay_summary.json. Mode "strict" must reproduce the original run.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omnisg.core.context import PipelineContext  # noqa: E402
from omnisg.operators import pc_node_first as pnf  # noqa: E402


SYNONYMS = {
    "wastebasket": "trash can", "trash bin": "trash can", "garbage can": "trash can",
    "waste bin": "trash can", "bin": "trash can", "couch": "sofa", "tv": "television",
    "skylight": "window", "armchair": "chair", "office chair": "chair",
    "desk chair": "chair", "nightstand": "nightstand", "bedside table": "nightstand",
    "papers": "paper", "paper stack": "paper", "apples": "apple",
}


def _singular(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "sses", "xes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")) and len(word) > 3:
        return word[:-1]
    return word


def rule_label_map(labels):
    base = {}
    for label in labels:
        words = label.split()
        norm = " ".join(words[:-1] + [_singular(words[-1])]) if words else label
        base[label] = SYNONYMS.get(label, SYNONYMS.get(norm, norm))
    present = set(base.values())
    out = {}
    for label, norm in base.items():
        head = norm.split()[-1]
        out[label] = head if (" " in norm and head in present) else norm
    return out


VLM_SYSTEM = """You build a scene-level object concept table for multi-view 3D
instance fusion. The input lists object labels that a vision model gave to
observations of ONE indoor scene, each from a different rendered viewpoint, so
the same physical object may carry different labels in different views.
Map every input label to one canonical concept name:
- merge synonyms, plural/spelling variants and subtypes into one concept when
  they could name the same physical object from another viewpoint (e.g.
  "office chair" and "chair"; "trash bin" and "wastebasket");
- prefer the shorter, more general name that already appears in the input;
- keep genuinely different object classes separate (e.g. do not merge "desk"
  with "chair", or "pillow" with "sofa");
- every input label must appear exactly once as a key.
Return ONLY JSON: {"mapping": {"<input label>": "<canonical concept>", ...}}"""


def vlm_label_map(labels, counts, model, registry, cache: Path):
    if cache.exists():
        return json.loads(cache.read_text())["mapping"]
    from omnisg.llm import LLMClient, resolve_model
    entry = resolve_model(model, registry)
    user = json.dumps({"labels": [{"label": l, "observations": counts[l]} for l in labels]},
                      ensure_ascii=False, indent=1)
    raw = LLMClient(entry).chat_json(VLM_SYSTEM, user)
    mapping = {str(k).strip().lower(): str(v).strip().lower()
               for k, v in (raw.get("mapping") or {}).items()}
    missing = [l for l in labels if l not in mapping]
    for l in missing:
        mapping[l] = l
    cache.write_text(json.dumps({"model": entry["name"], "system_prompt": VLM_SYSTEM,
                                 "user_prompt": user, "raw_response": raw,
                                 "missing_filled_identity": missing, "mapping": mapping},
                                indent=2, ensure_ascii=False))
    return mapping


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--mode", default="strict", choices=["strict", "relaxed", "exempt", "off"])
    ap.add_argument("--labels", default="none", choices=["none", "rule", "vlm"])
    ap.add_argument("--model", default="gpt-5.6-luna")
    ap.add_argument("--min-kept-points", type=int, default=None)
    ap.add_argument("--min-kept-fraction", type=float, default=None)
    ap.add_argument("--min-kept-max-votes", type=int, default=None)
    args = ap.parse_args()

    run, nf = args.run_dir, args.run_dir / "3d" / "node_first"
    config = copy.deepcopy(json.loads((run / "config.json").read_text()))
    fusion_cfg = config["pointcloud"]["node_first"].setdefault("fusion", {})
    # "off" disables the core (chain) check entirely: plain union-find components.
    fusion_cfg["core_check"] = args.mode != "off"
    fusion_cfg["vlm_merge_core_check"] = "strict" if args.mode == "off" else args.mode
    if args.min_kept_points is not None:
        fusion_cfg["min_kept_points"] = args.min_kept_points
    if args.min_kept_fraction is not None:
        fusion_cfg["min_kept_fraction"] = args.min_kept_fraction
    if args.min_kept_max_votes is not None:
        fusion_cfg["min_kept_max_votes"] = args.min_kept_max_votes

    points = np.fromfile(run / "3d" / "points.bin", dtype=np.float32).reshape(-1, 3).astype(np.float64)
    meta = json.loads((nf / "backprojected_candidates.json").read_text())
    arrays = np.load(nf / "backprojected_candidates.npz")
    candidates = []
    for cand in meta["candidates"]:
        cand = dict(cand)
        cand["point_idx"] = arrays[cand["candidate_id"]].astype(np.int64)
        candidates.append(cand)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    label_map = None
    if args.labels != "none":
        from collections import Counter
        counts = Counter(c["label"].strip().lower() for c in candidates)
        labels = sorted(counts)
        if args.labels == "rule":
            label_map = rule_label_map(labels)
            (args.out_dir / "label_map.json").write_text(json.dumps({"mapping": label_map}, indent=2))
        else:
            label_map = vlm_label_map(labels, counts, args.model, config.get("registry"),
                                      args.out_dir / "label_map.json")
        for cand in candidates:
            cand["observed_label"] = cand["label"]
            cand["label"] = label_map[cand["label"].strip().lower()]

    cached = json.loads((nf / "fusion_pairs.json").read_text())
    decisions = {p["pair_id"]: p["vlm_decision"] for p in cached["pairs"] if "vlm_decision" in p}

    def cached_verify(ctx, pairs, cfg, out_dir):
        missing = [p["pair_id"] for p in pairs if p["pair_id"] not in decisions]
        if missing:
            raise RuntimeError(f"{len(missing)} ambiguous pairs have no cached VLM decision: {missing[:5]}")
        return [decisions[p["pair_id"]] for p in pairs], 0

    pnf._verify_ambiguous = cached_verify
    (args.out_dir / "node_first").mkdir(parents=True, exist_ok=True)
    ctx = PipelineContext(modality="pointcloud", config=config, state={
        "pc": {"points": points}, "pc_node_first_candidates": candidates,
        "pc_dir": str(args.out_dir)})
    pnf.pc_node_first_fusion(ctx)

    summary = {"run_dir": str(run), "mode": args.mode, "labels": args.labels,
               "concepts_before": len({c.get("observed_label", c["label"]) for c in candidates}),
               "concepts_after": len({c["label"] for c in candidates}), **ctx.state["_last_output"],
               "cached_vlm_decisions": len(decisions),
               "chain_rejections": len(json.loads(
                   (args.out_dir / "node_first" / "fusion_pairs.json").read_text())["chain_rejections"])}
    (args.out_dir / "replay_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
