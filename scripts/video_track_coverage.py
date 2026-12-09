"""Per-frame coverage of predicted track masks (share of the frame covered by any track mask).
No GT. Usage: video_track_coverage.py --run-dir RUN [--low 0.3] -> RUN/track_coverage.json"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omnisg.vision.rle import decode_mask

ap = argparse.ArgumentParser(); ap.add_argument('--run-dir', required=True); ap.add_argument('--low', type=float, default=0.3)
a = ap.parse_args(); D = Path(a.run_dir)
g = json.load(open(D / 'scene_graph.json')); assoc = json.load(open(D / 'video' / 'association.json'))
union = {}
for n in g['nodes']:
    gr = n.get('grounding') or {}
    if gr.get('type') != 'video_track': continue
    for r in gr['track']:
        if r.get('mask_rle'):
            m = decode_mask(r['mask_rle']); f = int(r['frame'])
            union[f] = m if f not in union else (union[f] | m)
frames = sorted(union); cov = {f: float(union[f].mean()) for f in frames}
vals = np.array(list(cov.values())) if cov else np.zeros(1)
out = {'run_dir': str(D), 'stride': assoc.get('propagate_stride_actual'), 'frames_with_masks': len(frames),
       'mean_coverage': float(vals.mean()), 'median_coverage': float(np.median(vals)),
       'low_threshold': a.low, 'frames_below_low': int((vals < a.low).sum()),
       'share_below_low': float((vals < a.low).mean()), 'nodes': len(g['nodes']), 'edges': len(g['edges']),
       'per_frame': cov}
json.dump(out, open(D / 'track_coverage.json', 'w'), indent=1)
print({k: v for k, v in out.items() if k != 'per_frame'})
