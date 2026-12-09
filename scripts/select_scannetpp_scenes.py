"""Pre-register the ScanNet++ scenes for the point-cloud experiments.

Rule (fixed before any model output exists):
  * candidates = scenes of the official `nvs_sem_val` split (full annotation);
  * evaluation types = EVAL_TYPES; for each type, sort the scene ids and draw
    one primary and one reserve scene with numpy default_rng(seed);
    the reserve is used only if the primary is unusable (missing/corrupt files);
  * development scene = one scene drawn from the val scenes whose type is NOT
    an evaluation type, so tuning on it cannot leak into same-type test scenes;
  * annotation order of the five evaluation scenes = a seeded permutation.
No model is called; no scene file is read.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path("datasets/ScanNetPP")
EVAL_TYPES = ["bedroom / hotel", "bathroom", "kitchen", "living room / lounge", "office"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    types = json.load(open(ROOT / "metadata/scene_types.json", encoding="utf-8"))
    val = sorted(s.strip() for s in open(ROOT / "splits/nvs_sem_val.txt") if s.strip())
    missing = [s for s in val if s not in types]
    if missing:
        raise SystemExit(f"scenes without a type: {missing}")
    rng = np.random.default_rng(args.seed)

    eval_rows = []
    for t in EVAL_TYPES:
        pool = [s for s in val if types[s] == t]
        if len(pool) < 2:
            raise SystemExit(f"type {t!r}: only {len(pool)} scene(s), need a primary and a reserve")
        primary, reserve = (pool[i] for i in rng.choice(len(pool), size=2, replace=False))
        eval_rows.append({"scene_type": t, "scene_id": primary, "reserve_id": reserve})
    order = rng.permutation(len(eval_rows)).tolist()
    for rank, i in enumerate(order, start=1):
        eval_rows[i]["annotation_order"] = rank

    dev_pool = [s for s in val if types[s] not in EVAL_TYPES]
    dev = dev_pool[int(rng.integers(len(dev_pool)))]
    rows = [{"role": "dev", "annotation_order": "", "scene_type": types[dev],
             "scene_id": dev, "reserve_id": ""}]
    rows += [{"role": "eval", **r} for r in sorted(eval_rows, key=lambda r: r["annotation_order"])]

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["role", "annotation_order", "scene_type",
                                          "scene_id", "reserve_id"])
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
