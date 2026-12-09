"""One image per fused 3D instance: scene top-down (instance highlighted) + zoomed oblique view of the instance with context.

Usage: python scripts/viz_pc_instance_masks.py --points-dir <run>/3d --variant-dir <replay_out_or_run>/node_first-parent --out <dir>
Reads <variant-dir>/node_first/final_instances.{json,npz} (point indices into <points-dir>/points.bin, colors.bin).
"""
import argparse, json, re
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--points-dir', required=True); ap.add_argument('--variant-dir', required=True)
    ap.add_argument('--out', required=True); a = ap.parse_args()
    pd = Path(a.points_dir); P = np.fromfile(pd / 'points.bin', np.float32).reshape(-1, 3)
    C = np.fromfile(pd / 'colors.bin', np.uint8).reshape(-1, 3) / 255.0
    vd = Path(a.variant_dir) / 'node_first'; meta = json.loads((vd / 'final_instances.json').read_text())['instances']
    z = np.load(vd / 'final_instances.npz'); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    zc = P[:, 2]; ceil = np.percentile(zc, 97)
    keep = zc < ceil - 0.05  # drop ceiling for top-down
    rng = np.random.default_rng(0); bg = np.where(keep)[0]; bg = bg[rng.permutation(len(bg))[:120000]]
    rows = []
    for m in meta:
        key = f"instance_{m['id']:04d}"; idx = z[key] if key in z.files else np.zeros(0, np.uint32)
        lab = m.get('label') or '?'; name = f"{m['id']:03d}_{re.sub(r'[^A-Za-z0-9]+', '_', lab).strip('_')}"
        fig = plt.figure(figsize=(14, 6.5))
        ax = fig.add_subplot(1, 2, 1)
        ax.scatter(P[bg, 0], P[bg, 1], s=0.3, c=np.full((len(bg), 3), .78), linewidths=0)
        if len(idx):
            ax.scatter(P[idx, 0], P[idx, 1], s=1.5, c='red', linewidths=0)
        ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); ax.set_title('top-down (ceiling removed), instance in red')
        ax2 = fig.add_subplot(1, 2, 2, projection='3d')
        if len(idx):
            Q = P[idx]; lo, hi = Q.min(0), Q.max(0); c = (lo + hi) / 2; r = max(.3, float((hi - lo).max()) * .75)
            near = np.where(np.all(np.abs(P - c) < r, 1))[0]; near = near[rng.permutation(len(near))[:60000]]
            ax2.scatter(*P[near].T, s=0.6, c=C[near] * .5 + .5, linewidths=0, alpha=.5)
            sub = idx if len(idx) < 40000 else idx[rng.permutation(len(idx))[:40000]]
            ax2.scatter(*P[sub].T, s=2, c='red', linewidths=0)
            ax2.set_xlim(c[0] - r, c[0] + r); ax2.set_ylim(c[1] - r, c[1] + r); ax2.set_zlim(c[2] - r, c[2] + r)
            ax2.view_init(elev=30, azim=-60)
        ax2.set_axis_off(); ax2.set_title('zoom (scene colours faded, instance red)')
        fig.suptitle(f"#{m['id']}  {lab}   points={len(idx)}  votes={m.get('votes')}  conf={m.get('confidence', 0):.2f}  "
                     f"raw={m.get('raw_label')}  sources={','.join(m.get('mask_sources', []))}", fontsize=11)
        fig.tight_layout(); fig.savefig(out / f'{name}.jpg', dpi=90); plt.close(fig)
        rows.append(dict(id=m['id'], label=lab, raw_label=m.get('raw_label'), points=int(len(idx)), votes=m.get('votes'), file=f'{name}.jpg'))
    (out / 'index.json').write_text(json.dumps(rows, indent=1)); print(out, len(rows))


if __name__ == '__main__':
    main()
