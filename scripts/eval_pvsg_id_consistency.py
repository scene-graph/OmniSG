"""Score identity consistency of OmniSG video tracks against PVSG GT masks.

Examples
  # real run: final video scene graph + the keyframes that were processed
  python scripts/eval_pvsg_id_consistency.py --mask-dir <PVSG>/vidor/masks/<id> \
      --pred <run>/scene_graph.json --frames 0,14,27,43,54,65,80,94 -o out.json

  # naive baselines from the cached per-frame graphs (no model calls)
  python scripts/eval_pvsg_id_consistency.py --mask-dir ... \
      --frame-graphs <run>/<video>_omnisg/frame_graphs.json --baseline same_label

  # check the scorer itself against real GT masks
  python scripts/eval_pvsg_id_consistency.py --mask-dir ... --frames 0,14,27 --selftest

Class-agnostic: only geometry decides identity. The IoU threshold, --things-only
and --min-area-ratio must be fixed before looking at any results.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from omnisg.eval import video_identity as vi  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mask-dir", required=True, help="PVSG masks/<video_id> directory")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--pred", help="OmniSG video SceneGraph JSON")
    src.add_argument("--frame-graphs", help="frame_graphs.json (per-frame entities)")
    ap.add_argument("--baseline", choices=["unique", "same_label"],
                    help="how to turn --frame-graphs into tracks")
    ap.add_argument("--frames", help="comma-separated GT frame indices to evaluate")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--things-only", action="store_true",
                    help="drop 'stuff' GT objects (needs --pvsg-json and --video-id)")
    ap.add_argument("--pvsg-json")
    ap.add_argument("--video-id")
    ap.add_argument("--min-area-ratio", type=float, default=0.0)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("-o", "--output")
    args = ap.parse_args()

    frames = [int(v) for v in args.frames.split(",")] if args.frames else None
    allowed = None
    if args.things_only:
        if not (args.pvsg_json and args.video_id):
            ap.error("--things-only needs --pvsg-json and --video-id")
        allowed = vi.thing_ids(args.pvsg_json, args.video_id)

    if args.selftest:
        if not frames:
            ap.error("--selftest needs --frames")
        result = vi.selftest(args.mask_dir, frames, args.min_area_ratio)
        print(json.dumps(result, indent=2))
        return 0 if result["perfect_ok"] and result["swap_detected"] in (True, None) else 1

    if args.frame_graphs:
        if not args.baseline:
            ap.error("--frame-graphs needs --baseline")
        frames = frames or vi.keyframes_from_frame_graphs(args.frame_graphs)
        tracks = vi.tracks_from_frame_graphs(args.frame_graphs, args.baseline)
    elif args.pred:
        if not frames:
            ap.error("--pred needs --frames (the keyframes that were processed)")
        tracks = vi.tracks_from_scene_graph(args.pred, frames)
    else:
        ap.error("give --pred, --frame-graphs or --selftest")

    gt = vi.load_gt_masks(args.mask_dir, frames, allowed, args.min_area_ratio)
    result = vi.evaluate(tracks, gt, args.iou)
    result["settings"] = {"things_only": bool(allowed), "min_area_ratio": args.min_area_ratio,
                          "frames": frames, "baseline": args.baseline}
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
