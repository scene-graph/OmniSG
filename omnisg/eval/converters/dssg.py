"""3DSSG (3RScan) → unified SceneGraph converter (M5-c).

GT sources (a 3RScan scene directory + 3DSSG relationship annotations):
  - labels.instances.annotated.v2.ply — per-vertex objectId → GT instance point sets
  - semseg.v2.json                    — objectId → label
  - relationships*.json               — {"scans": [{scan, objects, relationships:
                                         [[s_id, o_id, pred_idx, pred_name], ...]}]}

Node grounding is pc_segment: the OBB is computed directly from the GT instance
point set with the same upright_obb (upright, yaw-only) used by the parsing
pipeline — pred/GT share one convention, so 3D IoU is comparable.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from ...core.schema import Box3D, Edge, Meta, Node, PCSegmentGrounding, SceneGraph


def _find_scan_entry(relationships_path: str, scan_id: str) -> Optional[dict]:
    data = json.loads(Path(relationships_path).read_text(encoding="utf-8"))
    for scan in data.get("scans", []):
        if scan.get("scan") == scan_id:
            return scan
    return None


def dssg_to_graph(scan_dir: str,
                  relationships_path: Optional[str] = None) -> SceneGraph:
    """One 3RScan scene directory → GT SceneGraph.

    When relationships_path is omitted, look in scan_dir's parent directory for
    relationships.json / relationships_validation.json / relationships_train.json in order.
    Keep only instances involved in the relationship annotations (plus those annotated in semseg).
    """
    import numpy as np

    from ...vision.pointcloud import load_pointcloud, upright_obb

    scan_path = Path(scan_dir)
    scan_id = scan_path.name
    if relationships_path is None:
        for cand in ("relationships.json", "relationships_validation.json",
                     "relationships_train.json"):
            p = scan_path.parent / cand
            if p.exists():
                entry = _find_scan_entry(str(p), scan_id)
                if entry is not None:
                    relationships_path = str(p)
                    break
        else:
            entry = None
    else:
        entry = _find_scan_entry(relationships_path, scan_id)
    if entry is None:
        raise ValueError(f"scan {scan_id!r} not found in any relationships json")

    ply = scan_path / "labels.instances.annotated.v2.ply"
    data = load_pointcloud(str(ply))
    gt = data["gt_instance"]
    if gt is None:
        raise ValueError(f"{ply} has no per-vertex objectId annotations")
    labels = {int(k): str(v) for k, v in (entry.get("objects") or {}).items()}
    if data.get("gt_labels"):
        for k, v in data["gt_labels"].items():
            labels.setdefault(int(k), v)

    nodes = []
    id_map: dict[int, str] = {}
    for oid in sorted(labels):
        idx = np.nonzero(gt == oid)[0]
        if len(idx) == 0:
            continue
        obb = upright_obb(data["points"][idx])
        node_id = f"n{oid}"
        id_map[oid] = node_id
        nodes.append(Node(
            id=node_id, label=labels[oid],
            grounding=PCSegmentGrounding(
                bbox3d=Box3D(center=[round(c, 3) for c in obb["center"]],
                             size=[round(s, 3) for s in obb["size"]],
                             rotation=[round(obb["yaw"], 4)]))))

    edges = []
    for rel in entry.get("relationships", []):
        s_id, o_id, _, pred = int(rel[0]), int(rel[1]), rel[2], str(rel[3])
        if pred == "none":
            continue
        subj, obj = id_map.get(s_id), id_map.get(o_id)
        if not subj or not obj or subj == obj:
            continue
        edges.append(Edge(id=f"e{len(edges)}", subject=subj,
                          predicate=pred.strip().lower(), object=obj))

    return SceneGraph(
        meta=Meta(modality="pointcloud", source_file=str(ply), model="3dssg-gt"),
        nodes=nodes, edges=edges)
