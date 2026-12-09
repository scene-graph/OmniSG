"""Convert a 3RScan ``sequence/`` folder into OmniSG's RGB-D input format (camera.json).

3RScan (Tango) stores 960x540 colour, 224x172 depth (.pgm, mm) with separate intrinsics
and identity colour/depth extrinsics (same optical centre). Depth is resampled to the
colour grid with nearest neighbour (no depth mixing across edges): a colour pixel x maps
to depth pixel K_d K_c^-1 x. Poses (frame-*.pose.txt) are camera-to-world in the scan
frame, the same frame as mesh.refined.v2.obj.

Usage: python scripts/convert_3rscan_sequence.py <scan>/sequence <out_dir> [--stride N]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image


def read_info(path: Path) -> dict:
    info = {}
    for line in path.read_text().splitlines():
        if '=' in line:
            key, value = (s.strip() for s in line.split('=', 1))
            info[key] = value
    def matrix(key):
        return np.array([float(v) for v in info[key].split()]).reshape(4, 4)[:3, :3]
    return {'color_size': (int(info['m_colorWidth']), int(info['m_colorHeight'])),
            'depth_size': (int(info['m_depthWidth']), int(info['m_depthHeight'])),
            'depth_shift': float(info['m_depthShift']),
            'Kc': matrix('m_calibrationColorIntrinsic'), 'Kd': matrix('m_calibrationDepthIntrinsic'),
            'Ec': np.array([float(v) for v in info['m_calibrationColorExtrinsic'].split()]).reshape(4, 4),
            'Ed': np.array([float(v) for v in info['m_calibrationDepthExtrinsic'].split()]).reshape(4, 4)}


def convert(sequence: Path, out: Path, stride: int = 1) -> dict:
    info = read_info(sequence / '_info.txt')
    if not (np.allclose(info['Ec'], np.eye(4)) and np.allclose(info['Ed'], np.eye(4))):
        raise ValueError('only identity colour/depth extrinsics are supported')
    (cw, ch), (dw, dh) = info['color_size'], info['depth_size']
    ys, xs = np.mgrid[0:ch, 0:cw]
    rays = np.stack([xs, ys, np.ones_like(xs)], -1).reshape(-1, 3).astype(float)
    mapped = rays @ (info['Kd'] @ np.linalg.inv(info['Kc'])).T
    du = np.round(mapped[:, 0] / mapped[:, 2]).astype(int)
    dv = np.round(mapped[:, 1] / mapped[:, 2]).astype(int)
    inside = (du >= 0) & (du < dw) & (dv >= 0) & (dv < dh)
    ids = sorted(int(m.group(1)) for p in sequence.glob('frame-*.color.jpg')
                 if (m := re.match(r'frame-(\d+)\.color\.jpg', p.name)))
    (out / 'color').mkdir(parents=True, exist_ok=True)
    (out / 'depth').mkdir(parents=True, exist_ok=True)
    frames = []
    for i in ids[::stride]:
        stem = f'frame-{i:06d}'
        depth = np.asarray(Image.open(sequence / f'{stem}.depth.pgm')).astype(np.int64)
        if depth.shape != (dh, dw):
            raise ValueError(f'{stem}: unexpected depth size {depth.shape}')
        resampled = np.zeros(ch * cw, np.uint16)
        resampled[inside] = np.clip(depth[dv[inside], du[inside]], 0, 65535)
        Image.fromarray(resampled.reshape(ch, cw)).save(out / 'depth' / f'{stem}.png')
        Image.open(sequence / f'{stem}.color.jpg').convert('RGB').save(out / 'color' / f'{stem}.jpg', quality=95)
        pose = np.loadtxt(sequence / f'{stem}.pose.txt').reshape(4, 4)
        frames.append({'color': f'color/{stem}.jpg', 'depth': f'depth/{stem}.png', 'camera_to_world': pose.tolist()})
    Kc = info['Kc']
    manifest = {'intrinsics': {'fx': Kc[0, 0], 'fy': Kc[1, 1], 'cx': Kc[0, 2], 'cy': Kc[1, 2]},
                'depth_scale': info['depth_shift'], 'frames': frames,
                'source': str(sequence), 'note': '3RScan depth resampled (nearest) to the colour grid'}
    (out / 'camera.json').write_text(json.dumps(manifest, indent=1))
    return {'frames': len(frames), 'color_size': [cw, ch], 'depth_size': [dw, dh]}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('sequence', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--stride', type=int, default=1)
    args = parser.parse_args()
    print(convert(args.sequence, args.out, args.stride))
