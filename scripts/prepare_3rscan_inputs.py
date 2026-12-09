"""Build GT-free pipeline inputs for 3RScan scans.

For each scan id, <out>/<scan>/ gets:
  mesh.ply                 vertices + triangles of mesh.refined.v2.obj, vertex colours sampled
                           from the UV texture (same vertex order as the OBJ, so the textured
                           UV renderer can be used), NO objectId field
  mesh.refined.v2.obj/.mtl/_0.png   symlinks (needed by the textured renderer)
GT files (labels.instances.annotated.v2.ply, semseg.v2.json, segs) are NOT linked.

Usage: python scripts/prepare_3rscan_inputs.py --data <3RScan/data> --out <3RScan_input> \
         --manifest-root outputs/pc_eval_inputs_20261108 ID [ID ...]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

from omnisg.vision.pointcloud import _true_colors_from_mesh

LINKS = ["mesh.refined.v2.obj", "mesh.refined.mtl", "mesh.refined_0.png"]


def read_obj(path):
    verts, faces = [], []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == "v":
            verts.append((float(t[1]), float(t[2]), float(t[3])))
        elif t[0] == "f":
            idx = [int(tok.split("/")[0]) for tok in t[1:]]
            idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
            for k in range(1, len(idx) - 1):  # fan-triangulate
                faces.append((idx[0], idx[k], idx[k + 1]))
    return np.asarray(verts, np.float32), np.asarray(faces, np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest-root", required=True)
    ap.add_argument("ids", nargs="+")
    a = ap.parse_args()
    for sid in a.ids:
        src, dst = Path(a.data) / sid, Path(a.out) / sid
        dst.mkdir(parents=True, exist_ok=True)
        for name in LINKS:
            link = dst / name
            if not link.exists():
                link.symlink_to(src / name)
        V, F = read_obj(src / "mesh.refined.v2.obj")
        C = _true_colors_from_mesh(dst / "mesh.ply", V)
        if C is None:
            raise RuntimeError(f"{sid}: texture colour sampling failed")
        vert = np.empty(len(V), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"),
                                       ("red", "u1"), ("green", "u1"), ("blue", "u1")])
        vert["x"], vert["y"], vert["z"] = V[:, 0], V[:, 1], V[:, 2]
        vert["red"], vert["green"], vert["blue"] = C[:, 0], C[:, 1], C[:, 2]
        face = np.empty(len(F), dtype=[("vertex_indices", "i4", (3,))])
        face["vertex_indices"] = F
        PlyData([PlyElement.describe(vert, "vertex"), PlyElement.describe(face, "face")],
                text=False).write(str(dst / "mesh.ply"))
        m = Path(a.manifest_root) / sid
        m.mkdir(parents=True, exist_ok=True)
        (m / "manifest.json").write_text(json.dumps(
            [{"id": f"3dssg_{sid}", "modality": "pointcloud", "source": str(dst / "mesh.ply")}], indent=2))
        print(sid, f"{len(V)} verts {len(F)} faces, colour mean {C.mean(0).round(1).tolist()}")


if __name__ == "__main__":
    main()
