"""Select the frozen 10-video PVSG subset (4 VidOR / 4 EPIC-KITCHENS / 2 Ego4D).

Rule (fixed before any model output was seen):
  * candidates = videos with integrity_status == "verified" in the 62-video
    PVSG `val` manifest (relation_interval_review and failed are excluded);
  * per source, sort by video_id, then numpy default_rng(seed).choice without
    replacement.
No model is called and no data is modified.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

QUOTA = {"vidor": 4, "epic_kitchen": 4, "ego4d": 2}
MANIFEST = "data/splits/pvsg_val_62_manifest.csv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", required=True)
    ap.add_argument("--base-selection",
                    help="existing selection CSV; keep its videos and only refill "
                         "the slots freed by --exclude (all other videos unchanged)")
    ap.add_argument("--exclude", action="append", default=[],
                    help="video_id to drop (repeatable); requires --base-selection")
    args = ap.parse_args()
    if args.exclude and not args.base_selection:
        ap.error("--exclude requires --base-selection")

    rows = list(csv.DictReader(open(args.manifest, encoding="utf-8")))
    rng = np.random.default_rng(args.seed)
    chosen = []
    if args.base_selection:
        base = list(csv.DictReader(open(args.base_selection, encoding="utf-8")))
        unknown = set(args.exclude) - {r["video_id"] for r in base}
        if unknown:
            raise SystemExit(f"--exclude not in base selection: {sorted(unknown)}")
        kept = [r for r in base if r["video_id"] not in args.exclude]
        taken = {r["video_id"] for r in base}          # never re-pick a video that was in the base
        chosen = list(kept)
        for source, count in QUOTA.items():
            need = count - sum(r["source"] == source for r in kept)
            if need <= 0:
                continue
            pool = sorted((r for r in rows if r["source"] == source
                           and r["integrity_status"] == "verified"
                           and r["video_id"] not in taken
                           and r["video_id"] not in args.exclude),
                          key=lambda r: r["video_id"])
            if len(pool) < need:
                raise SystemExit(f"{source}: only {len(pool)} candidates left, need {need}")
            idx = sorted(rng.choice(len(pool), size=need, replace=False).tolist())
            chosen.extend(pool[i] for i in idx)
        chosen.sort(key=lambda r: (list(QUOTA).index(r["source"]), r["video_id"]))
    else:
        for source, count in QUOTA.items():
            pool = sorted((r for r in rows if r["source"] == source
                           and r["integrity_status"] == "verified"),
                          key=lambda r: r["video_id"])
            if len(pool) < count:
                raise SystemExit(f"{source}: only {len(pool)} verified videos, need {count}")
            idx = sorted(rng.choice(len(pool), size=count, replace=False).tolist())
            chosen.extend(pool[i] for i in idx)

    fields = ["video_id", "source", "video_path", "frame_path", "mask_path", "fps",
              "width", "height", "duration", "total_frames"]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(chosen)
    print(f"wrote {out} ({len(chosen)} videos, seed={args.seed})")


if __name__ == "__main__":
    main()
