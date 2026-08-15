"""M5-c upper-bound study: geometric relation rules vs 3DSSG ground truth.

Setting (isolates relation-rule quality from segmentation/naming errors):
  - segmentation = GT (3RScan objectId annotations)
  - labels       = segmentation hints (semseg names, VLM skipped)
  - relations    = our deterministic geometric rules (3DSSG definitions)

Usage:  python scripts/eval_dssg_upper_bound.py [examples/3D]
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from omnisg import parse  # noqa: E402
from omnisg.eval import evaluate, report_to_markdown  # noqa: E402
from omnisg.eval.converters import dssg_to_graph  # noqa: E402

SCAN_PLY = "labels.instances.annotated.v2.ply"

CONFIG = {"pointcloud": {"seg": "gt", "label_source": "hint",
                         "semantic_relations": False},
          "registry": None}


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "examples/3D")
    scans = sorted(p for p in root.iterdir()
                   if p.is_dir() and (p / SCAN_PLY).exists())
    if not scans:
        raise SystemExit(f"no 3RScan scan dirs under {root}")

    preds, gts = [], []
    for scan in scans:
        try:
            gt = dssg_to_graph(str(scan))
        except ValueError as exc:  # scan without 3DSSG annotations
            print(f"skip {scan.name[:8]}: {exc}")
            continue
        pred = parse(str(scan / SCAN_PLY), model="mock", config=dict(CONFIG))
        preds.append(pred)
        gts.append(gt)
        print(f"{scan.name[:8]}: pred {len(pred.nodes)}n/{len(pred.edges)}e "
              f"vs gt {len(gt.nodes)}n/{len(gt.edges)}e")

    report = evaluate(preds, gts, protocols="all",
                      triplet_metrics=["recall", "ng_recall", "mean_recall"],
                      other_metrics="all", match="synset", ks=[50, 100])
    print()
    print(report_to_markdown(report))


if __name__ == "__main__":
    main()
