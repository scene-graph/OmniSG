#!/usr/bin/env python
"""Re-run a finished point-cloud node-first run from its SAM3 masks onward.

Reuses the source run's VLM node discovery (view_nodes.json), back-projected SAM3
candidates and cached fusion-verification VLM decisions; re-runs, with the given
(frozen) config: pc_load, pc_render_views, fusion, pc_relations (new VLM calls)
and graph building. Used on 2026-11-11 to rebuild the point-cloud eval scene
graphs after fusion.core_check was switched off.

  python scripts/rerun_pc_from_masks.py --src-run <old run dir> \
      --manifest <manifest.json> --output-dir <new empty dir> --config <frozen yaml> \
      --model gpt-5.6-luna [--request-timeout 180 --max-tokens 8192 --max-calls-per-job 300]

All arguments except --src-run are passed to scripts/run_multimodal.py, so the
output layout (config.json, steps.json, llm_calls/, 3d/, scene_graph.json,
summary.json) matches a normal eval run. The source run's node_first/ folder is
copied in first (fusion outputs are then overwritten) and its llm_calls/ are kept
as llm_calls_source_discovery/.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    argv = sys.argv[1:]
    if "--src-run" not in argv:
        raise SystemExit("--src-run is required")
    i = argv.index("--src-run")
    src = Path(argv[i + 1]).resolve()
    rest = argv[:i] + argv[i + 2:]
    nf_src = src / "3d" / "node_first"
    for f in ("view_nodes.json", "backprojected_candidates.json",
              "backprojected_candidates.npz", "fusion_pairs.json"):
        if not (nf_src / f).exists():
            raise SystemExit(f"source run lacks node_first/{f}")

    from omnisg.core import registry
    from omnisg.operators import pc_node_first as pnf
    import omnisg.operators  # noqa: F401  (register all operators)

    def node_dir(ctx):
        return Path(ctx.state["pc_dir"]) / "node_first"

    def cached_views(ctx):
        dst = node_dir(ctx)
        shutil.copytree(nf_src, dst, dirs_exist_ok=True)
        rows = json.loads((nf_src / "view_nodes.json").read_text())["views"]
        ctx.state["pc_node_first_view_results"] = rows
        ctx.state["pc_node_first_selected_views"] = [r["view"] for r in rows]
        ctx.state["_last_summary"] = (
            f"cached node discovery from {src.name}: {sum(len(r['nodes']) for r in rows)} "
            f"observations on {len(rows)} views (no new VLM calls)")
        ctx.state["_last_output"] = {"source_run": str(src), "views": len(rows)}
        return ctx

    def cached_masks(ctx):
        meta = json.loads((nf_src / "backprojected_candidates.json").read_text())
        arrays = np.load(nf_src / "backprojected_candidates.npz")
        candidates = []
        for cand in meta["candidates"]:
            cand = dict(cand)
            cand["point_idx"] = arrays[cand["candidate_id"]].astype(np.int64)
            candidates.append(cand)
        n_points = len(ctx.state["pc"]["points"])
        top = max(int(c["point_idx"].max()) for c in candidates if len(c["point_idx"]))
        if top >= n_points:
            raise RuntimeError(f"cached candidate point index {top} >= {n_points} loaded points")
        ctx.state["pc_node_first_candidates"] = candidates
        ctx.state["_last_summary"] = (
            f"cached SAM3 candidates from {src.name}: {len(candidates)} 3D candidates (no SAM3 run)")
        ctx.state["_last_output"] = {"source_run": str(src), "candidates": len(candidates)}
        return ctx

    cached = json.loads((nf_src / "fusion_pairs.json").read_text())
    decisions = {p["pair_id"]: p["vlm_decision"] for p in cached["pairs"] if "vlm_decision" in p}

    def cached_verify(ctx, pairs, cfg, out_dir):
        missing = [p["pair_id"] for p in pairs if p["pair_id"] not in decisions]
        if missing:
            raise RuntimeError(f"{len(missing)} ambiguous pairs lack a cached VLM decision: {missing[:5]}")
        return [decisions[p["pair_id"]] for p in pairs], 0

    registry._OPERATORS["pc_node_first_views"] = cached_views
    registry._OPERATORS["pc_node_first_masks"] = cached_masks
    pnf._verify_ambiguous = cached_verify

    import run_multimodal
    sys.argv = ["run_multimodal.py"] + rest
    code = run_multimodal.main()
    out = Path(rest[rest.index("--output-dir") + 1]).resolve()
    for job in out.iterdir():
        if job.is_dir() and (src / "llm_calls").exists():
            shutil.copytree(src / "llm_calls", job / "llm_calls_source_discovery", dirs_exist_ok=True)
            (job / "rerun_source.json").write_text(json.dumps(
                {"source_run": str(src), "reused": ["node discovery", "SAM3 candidates",
                 "fusion VLM decisions"], "rerun": ["pc_load", "pc_render_views", "fusion",
                 "pc_relations", "pc_node_first_build_graph"]}, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
