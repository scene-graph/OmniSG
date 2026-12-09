"""GT-free camera-shake score for PVSG val videos (pool = verified val-62 minus all eval selections), duration <= max.

Shake = high-frequency part of the camera trajectory: per sampled frame pair (fps_s), ORB matches ->
estimateAffinePartial2D -> translation (as fraction of the image diagonal) and rotation (deg). The cumulative
trajectory is smoothed with a moving average (window ~1 s); shake = RMS of (trajectory - smoothed trajectory),
reported per second. Also reports the share of frame pairs where estimation failed (blur / fast motion).
Usage: python scripts/pvsg_camera_shake.py --max-duration 60 --out <csv>
"""
from __future__ import annotations

import argparse, csv
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np

MANIFEST = "data/splits/pvsg_val_62_manifest.csv"
EVAL = ["data/splits/pvsg_video10_selection_seed42.csv", "data/splits/pvsg_video10_selection_seed42_v2.csv"]
DEV = "data/splits/pvsg_dev_videos_seed20261108.csv"


def shake(row, fps_s=5.0):
    cap = cv2.VideoCapture(row['video_path']); fps = cap.get(cv2.CAP_PROP_FPS) or 25; n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(fps / fps_s))); orb = cv2.ORB_create(1500); prev = None; T = []; fails = 0; pairs = 0
    for i in range(0, n, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY); s = 640 / max(g.shape); g = cv2.resize(g, None, fx=s, fy=s); diag = np.hypot(*g.shape)
        kp, des = orb.detectAndCompute(g, None)
        if prev is not None:
            pairs += 1; M = None
            if des is not None and prev[1] is not None and len(kp) > 20 and len(prev[0]) > 20:
                m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(prev[1], des)
                if len(m) >= 20:
                    a = np.float32([prev[0][x.queryIdx].pt for x in m]); b = np.float32([kp[x.trainIdx].pt for x in m])
                    M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3)
                    if M is not None and inl.sum() < 15:
                        M = None
            if M is None:
                fails += 1; T.append((0.0, 0.0, 0.0))
            else:
                T.append((M[0, 2] / diag, M[1, 2] / diag, np.degrees(np.arctan2(M[1, 0], M[0, 0]))))
        prev = (kp, des)
    cap.release()
    if len(T) < 5:
        return dict(row, shake_trans=np.nan, shake_rot=np.nan, fail_rate=1.0, mean_speed=np.nan)
    T = np.array(T); traj = np.cumsum(T, 0); w = max(3, int(fps_s)) | 1
    k = np.ones(w) / w; pad = np.pad(traj, ((w // 2, w // 2), (0, 0)), mode='edge')
    smooth = np.stack([np.convolve(pad[:, j], k, mode='valid') for j in range(3)], 1); r = traj - smooth
    return dict(row, shake_trans=float(np.sqrt((r[:, :2] ** 2).sum(1).mean()) * 100),  # % of diagonal
                shake_rot=float(np.sqrt((r[:, 2] ** 2).mean())), fail_rate=fails / max(1, pairs),
                mean_speed=float(np.linalg.norm(T[:, :2], axis=1).mean() * fps_s * 100))  # % diag per s


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--max-duration', type=float, default=60); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(MANIFEST, encoding='utf-8')))
    ev = {r['video_id'] for p in EVAL for r in csv.DictReader(open(p, encoding='utf-8'))}
    dev = {r['video_id'] for r in csv.DictReader(open(DEV, encoding='utf-8'))}
    pool = [r for r in rows if r.get('integrity_status') == 'verified' and r['video_id'] not in ev and float(r['duration']) <= a.max_duration]
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(shake, pool))
    for r in res:
        r['previous_dev'] = r['video_id'] in dev
    res.sort(key=lambda r: (r['shake_trans'] if np.isfinite(r['shake_trans']) else 1e9))
    keys = ['video_id', 'source', 'duration', 'width', 'height', 'fps', 'shake_trans', 'shake_rot', 'fail_rate', 'mean_speed', 'previous_dev', 'video_path']
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore'); w.writeheader(); w.writerows(res)
    print(f'pool {len(pool)} (eval excluded {len(ev)})')
    for r in res:
        print(f"{r['video_id'][:40]:40s} {r['source']:7s} {float(r['duration']):5.1f}s {r['width']}x{r['height']} shake={r['shake_trans']:.3f}% rot={r['shake_rot']:.3f} fail={r['fail_rate']:.2f} speed={r['mean_speed']:.2f} {'DEV' if r['previous_dev'] else ''}")


if __name__ == '__main__':
    main()
