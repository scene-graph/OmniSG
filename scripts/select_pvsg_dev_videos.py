"""Select PVSG DEVELOPMENT videos for tuning video-pipeline settings (2026-11-08).

Rule (fixed before any frame or model output of the picked videos was seen):
  * pool = integrity_status == "verified" in the PVSG val-62 manifest, minus every video in the
    evaluation selections v1 and v2 (so 0028_4021064662, already the dev/flow-check video, is
    excluded from the draw and listed separately as a fixed dev video);
  * quota per source: vidor 1, epic_kitchen 2, ego4d 2 (first-person videos weighted up because
    fast camera motion is what the keyframe rule must handle);
  * per source, sort by video_id, numpy default_rng(seed).choice without replacement.
Only train-split videos are not extracted on scratch, hence the unused val videos.
No model is called, no GT is read.
"""
import argparse, csv
from pathlib import Path
import numpy as np

QUOTA = {"vidor": 1, "epic_kitchen": 2, "ego4d": 2}
MANIFEST = "data/splits/pvsg_val_62_manifest.csv"
EVAL = ["data/splits/pvsg_video10_selection_seed42.csv", "data/splits/pvsg_video10_selection_seed42_v2.csv"]
FIXED_DEV = ["0028_4021064662"]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=20261108)
    ap.add_argument("--output", required=True); a = ap.parse_args()
    rows = list(csv.DictReader(open(MANIFEST, encoding="utf-8")))
    excluded = {r["video_id"] for p in EVAL for r in csv.DictReader(open(p, encoding="utf-8"))}
    rng = np.random.default_rng(a.seed); chosen = [dict(r, role="fixed_dev") for r in rows if r["video_id"] in FIXED_DEV]
    for source, count in QUOTA.items():
        pool = sorted((r for r in rows if r["source"] == source and r["integrity_status"] == "verified"
                       and r["video_id"] not in excluded), key=lambda r: r["video_id"])
        idx = sorted(rng.choice(len(pool), size=count, replace=False).tolist())
        chosen.extend(dict(pool[i], role="drawn_dev") for i in idx)
    fields = ["video_id", "source", "role", "video_path", "fps", "width", "height", "duration", "total_frames"]
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    with open(a.output, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(chosen)
    print(f"wrote {a.output}: {len(chosen)} dev videos (seed {a.seed}); eval videos excluded: {len(excluded)}")

if __name__ == "__main__":
    main()
