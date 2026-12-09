"""OmniSG command line: omnisg parse | serve | models."""
from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="omnisg", description="Omni-modal Scene Graph platform")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_parse = sub.add_parser("parse", help="parse input into a scene graph JSON")
    p_parse.add_argument("input", help="text file path, media file path, or raw text")
    p_parse.add_argument("-o", "--output", default=None, help="output JSON path (default: stdout)")
    p_parse.add_argument("--model", default=None, help="model name from configs/models.yaml")
    p_parse.add_argument("--config", default=None,
                         help="config yaml path (default: configs/config.yaml if present)")
    p_parse.add_argument("--modality", default=None,
                         choices=["text", "image", "video", "pointcloud", "rgbd"])

    p_node = sub.add_parser("node-first", help="run or inspect the node-first pairwise image pipeline")
    p_node.add_argument("input", help="image file")
    p_node.add_argument("--model", default=None, help="model name from configs/models.yaml")
    p_node.add_argument("--config", default=None, help="OmniSG YAML config")
    p_node.add_argument("--run-dir", default=None, help="artifact directory; created if absent")
    p_node.add_argument("--resume-from", default=None, help="resume from a node-first run directory")
    p_node.add_argument("--stop-after", default=None,
                        choices=["node_discovery", "grounding", "supplemental_discovery",
                                 "reconciliation", "pair_proposal",
                                 "pair_visualization", "edge_prediction", "edge_validation", "graph_assembly"])
    p_node.add_argument("--force-stage", default=None,
                        choices=["node_discovery", "grounding", "supplemental_discovery",
                                 "reconciliation", "pair_proposal",
                                 "pair_visualization", "edge_prediction", "edge_validation", "graph_assembly"])
    p_node.add_argument("--mock", action="store_true", help="use the deterministic offline provider")
    p_node.add_argument("-o", "--output", default=None, help="final SceneGraph JSON path")

    p_eval = sub.add_parser("eval", help="evaluate prediction against ground truth")
    p_eval.add_argument("pred", help="prediction SceneGraph JSON (or a JSON array)")
    p_eval.add_argument("gt", nargs="?", default=None,
                        help="ground-truth JSON (required unless --dataset is used)")
    p_eval.add_argument("--dataset", default=None,
                        help="built-in dataset name (vg150/psg/gqa, GT provided by the platform; pending)")
    p_eval.add_argument("--protocols", default="all",
                        help="protocols, comma-separated: phrase,sgdet,sgcls,predcls (default: all)")
    p_eval.add_argument("--triplet-metrics", default="all",
                        help="triplet metrics: recall,ng_recall,mean_recall,topk_accuracy (default: all)")
    p_eval.add_argument("--other-metrics", default="all",
                        help="other metrics: predicate,nodes,grounding,none (default: all)")
    p_eval.add_argument("--match", default="synset",
                        choices=["closed", "exact", "synset", "soft"])
    p_eval.add_argument("--iou", type=float, default=0.5, help="IoU threshold for localization protocols")
    p_eval.add_argument("--ks", default="20,50,100",
                        help="K values for Recall@K, comma-separated (@all is always included)")
    p_eval.add_argument("--vocab", default=None,
                        help='closed-vocab vocabulary json: {"labels": [...], "predicates": [...]}')
    p_eval.add_argument("--report", default=None, help="report output path (.json/.md/.csv by extension)")

    p_map = sub.add_parser("map-vocab", help="map prediction labels to a fixed vocabulary")
    p_map.add_argument("pred", help="original SceneGraph JSON array")
    p_map.add_argument("--vocab", required=True, help='GQA-200 vocabulary JSON with labels/predicates')
    p_map.add_argument("--output", required=True, help="new mapped prediction JSON path")
    p_map.add_argument("--model", default="sentence-transformers/all-mpnet-base-v2")
    p_map.add_argument("--device", default="auto")
    p_map.add_argument("--node-threshold", type=float, default=None)
    p_map.add_argument("--relation-threshold", type=float, default=None)
    p_map.add_argument("--node-aliases", default=None)
    p_map.add_argument("--relation-aliases", default=None)
    p_map.add_argument("--cache-dir", default=None)

    p_serve = sub.add_parser("serve", help="launch the web demo")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8230)

    p_models = sub.add_parser("models", help="list models / download local weights")
    p_models.add_argument("action", nargs="?", choices=["download"], default=None)
    p_models.add_argument("names", nargs="*", help="weights to download: sam3 (default: all)")

    p_cfg = sub.add_parser("config", help="configure model keys/endpoints "
                                          "(writes configs/models.local.yaml)")
    p_cfg.add_argument("model", nargs="?", help="model name; omit to show all")
    p_cfg.add_argument("--key", default=None, help="set API key for the model")
    p_cfg.add_argument("--base-url", default=None,
                       help="set endpoint base_url (e.g. a proxy or local vLLM server)")
    p_cfg.add_argument("--test", action="store_true", help="test connectivity")

    args = ap.parse_args(argv)

    if args.cmd == "parse":
        from omnisg import parse

        graph = parse(args.input, model=args.model, modality=args.modality,
                      config=args.config)
        if args.output:
            graph.to_json(args.output)
            print(f"wrote {args.output}  ({len(graph.nodes)} nodes, {len(graph.edges)} edges)")
        else:
            print(graph.to_json())
        return 0

    if args.cmd == "node-first":
        from pathlib import Path
        import yaml

        from omnisg.core import planner, runner
        from omnisg.core.context import PipelineContext

        config_path = args.config or ("configs/config.yaml" if Path("configs/config.yaml").exists() else None)
        config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) if config_path else {}
        config = config or {}
        image_config = config.setdefault("image", {})
        image_config["pipeline_mode"] = "node_first_pairwise"
        node_config = image_config.setdefault("node_first", {})
        if args.resume_from:
            resume_path = Path(args.resume_from)
            resume_dir = resume_path.parent if resume_path.is_file() else resume_path
            if not resume_dir.is_dir() or not (resume_dir / "manifest.json").is_file():
                raise ValueError("--resume-from must point to a node-first run directory or one of its artifacts")
            node_config["run_dir"] = str(resume_dir)
        elif args.run_dir:
            node_config["run_dir"] = args.run_dir
        if args.force_stage:
            node_config["force_stage"] = args.force_stage
        model = "mock" if args.mock else args.model
        steps = planner.plan("image", pipeline_mode="node_first_pairwise")
        if args.stop_after:
            stop_index = next(i for i, step in enumerate(steps) if step["id"] == args.stop_after)
            steps = steps[:stop_index + 1]
        ctx = PipelineContext(modality="image", source_file=args.input, model=model, config=config)
        ctx = runner.run(ctx, steps)
        run_dir = ctx.state["node_first_runtime"]["run_dir"]
        if ctx.graph is not None and args.output:
            ctx.graph.to_json(args.output)
            print(f"wrote {args.output} ({len(ctx.graph.nodes)} nodes, {len(ctx.graph.edges)} edges)")
        print(json.dumps({"run_dir": run_dir, "completed_stages": [s.id for s in ctx.steps
                           if s.status == "done"],
                          "graph_ready": ctx.graph is not None}, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "eval":
        from omnisg.eval import evaluate, report_to_csv, report_to_markdown

        if args.dataset:
            print(f"built-in dataset mode ({args.dataset}) is not wired up yet; "
                  f"use custom mode for now: omnisg eval pred.json gt.json")
            return 1
        if not args.gt:
            print("custom mode needs both pred and gt files")
            return 1
        def _split(v):
            if v == "all":
                return "all"
            if v == "none":
                return []
            return v.split(",")

        report = evaluate(args.pred, args.gt,
                          protocols=_split(args.protocols),
                          triplet_metrics=_split(args.triplet_metrics),
                          other_metrics=_split(args.other_metrics),
                          match=args.match, iou_threshold=args.iou,
                          ks=[int(v) for v in args.ks.split(",")],
                          vocab=args.vocab)
        if args.report:
            out = args.report
            if out.endswith(".md"):
                content = report_to_markdown(report)
            elif out.endswith(".csv"):
                content = report_to_csv(report)
            else:
                content = json.dumps(report, indent=2, ensure_ascii=False)
            with open(out, "w", encoding="utf-8") as f:
                f.write(content)
            print(f"wrote {out}")
        print(report_to_markdown(report))
        return 0

    if args.cmd == "map-vocab":
        from omnisg.vocab_mapping import map_prediction_file

        summary = map_prediction_file(
            args.pred, args.output, args.vocab,
            model_name=args.model, device=args.device,
            node_threshold=args.node_threshold,
            relation_threshold=args.relation_threshold,
            node_aliases=args.node_aliases,
            relation_aliases=args.relation_aliases,
            cache_dir=args.cache_dir,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "serve":
        import uvicorn

        print(f"OmniSG web demo → http://{args.host}:{args.port}")
        uvicorn.run("omnisg.server.app:app", host=args.host, port=args.port, log_level="info")
        return 0

    if args.cmd == "models":
        if args.action == "download":
            from huggingface_hub import snapshot_download

            from omnisg.llm.client import _load_dotenv

            _load_dotenv()  # gated repos need HF_TOKEN from .env

            repos = {
                "sam3": ("facebook/sam3", "checkpoints/sam3"),
                "sam2": ("facebook/sam2.1-hiera-large", "checkpoints/sam2"),
            }
            targets = args.names or list(repos)
            for name in targets:
                if name not in repos:
                    print(f"unknown weights {name!r} (available: {', '.join(repos)})")
                    return 1
                repo, local_dir = repos[name]
                print(f"downloading {repo} → {local_dir}/ …")
                try:
                    path = snapshot_download(repo, local_dir=local_dir)
                except Exception as exc:
                    msg = str(exc)
                    if "awaiting a review" in msg:
                        print(f"✗ access request for {repo} is still pending review by the repo owners. "
                              f"Watch your HF notifications/email and rerun once approved.")
                    elif "gated" in msg.lower() or "401" in msg:
                        print(f"✗ cannot access gated repo {repo}: accept the license on the model page "
                              f"and make sure HF_TOKEN in .env is valid.")
                    else:
                        print(f"✗ download failed: {msg[:300]}")
                    return 1
                print(f"  → {path}")
            return 0
        from omnisg.llm import list_models

        print(json.dumps(list_models(), indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "config":
        from omnisg.llm import LLMClient, load_registry, model_status, resolve_model, save_override

        if not args.model:
            rows = [model_status(m) for m in load_registry()["models"]]
            print(json.dumps(rows, indent=2, ensure_ascii=False))
            return 0
        if args.key or args.base_url:
            save_override(args.model, api_key=args.key, base_url=args.base_url)
            print(f"saved → configs/models.local.yaml")
        status = model_status(resolve_model(args.model))
        print(json.dumps(status, indent=2, ensure_ascii=False))
        if args.test:
            result = LLMClient(resolve_model(args.model)).ping()
            print(("✓ " if result["ok"] else "✗ ") + result["message"])
            return 0 if result["ok"] else 1
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
