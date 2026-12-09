#!/usr/bin/env python3
"""Export predicted track masks (left) next to PVSG GT thing masks (right) as video + sheets,
and per-GT-object best-mask-IoU diagnostics. Reads saved results only (no model, no API).
Usage: export_video_masks.py --run-dir RUN --video-id ID [--selection CSV] [--pvsg-json pvsg.json]
"""
import argparse, colorsys, csv, hashlib, json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / '.cache/visualization_deps'))
from omnisg.vision.rle import decode_mask
import imageio_ffmpeg

FONT = ImageFont.load_default(size=13)


def col(k):
    h = int(hashlib.md5(str(k).encode()).hexdigest()[:8], 16) / 2**32
    return tuple(int(255 * c) for c in colorsys.hsv_to_rgb(h, 0.85, 1.0))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--video-id', required=True)
    ap.add_argument('--selection', default=str(ROOT / 'data/splits/pvsg_video10_selection_seed42_v2.csv'))
    ap.add_argument('--pvsg-json', default='datasets/PVSG/pvsg.json')
    ap.add_argument('--output-dir')
    a = ap.parse_args()
    D = Path(a.run_dir); V = Path(a.output_dir) if a.output_dir else D / 'mask_viz'
    if V.exists() and any(V.iterdir()): ap.error('output directory must be empty')
    V.mkdir(parents=True, exist_ok=True)
    row = next(r for r in csv.DictReader(open(a.selection)) if r['video_id'] == a.video_id)
    frames = sorted(Path(row['frame_path']).glob('*.*')); masks = sorted(Path(row['mask_path']).glob('*.png'))
    fps = float(row['fps'])
    objs = {o['object_id']: o for o in next(v for v in json.load(open(a.pvsg_json))['data'] if v['video_id'] == a.video_id)['objects']}
    g = json.load(open(D / 'scene_graph.json'))
    tracks = {}
    for n in g['nodes']:
        gr = n.get('grounding') or {}
        if gr.get('type') != 'video_track': continue
        tid = n.get('track_id') or n['id']
        for r in gr['track']:
            if r.get('mask_rle'): tracks.setdefault(int(r['frame']), []).append((str(tid), n['label'], decode_mask(r['mask_rle'])))
    nf = min(len(frames), len(masks))

    def base(f): return np.array(Image.open(frames[f]).convert('RGB'))

    def pred_img(f):
        out = base(f).copy(); items = tracks.get(f, [])
        for tid, lab, m in sorted(items, key=lambda x: -x[2].sum()):
            out[m] = (0.45 * np.array(col(tid)) + 0.55 * out[m]).astype(np.uint8)
        im = Image.fromarray(out); d = ImageDraw.Draw(im)
        for tid, lab, m in items:
            if m.sum() >= 400:
                ys, xs = np.nonzero(m); d.text((xs.min() + 1, ys.min() + 1), f"{tid[-2:].lstrip('0')} {lab[:9]}", fill=col(tid), font=FONT, stroke_width=2, stroke_fill=(0, 0, 0))
        d.rectangle([0, 0, 250, 16], fill=(0, 0, 0)); d.text((3, 1), f'PRED masks frame {f}: {len(items)} tracks', fill=(255, 255, 255), font=FONT)
        return im

    gt_cache = {}
    def gt_arr(f):
        if f not in gt_cache: gt_cache[f] = np.array(Image.open(masks[f]))
        return gt_cache[f]

    def gt_img(f):
        arr = gt_arr(f); b = base(f); out = b.copy()
        ids = [int(i) for i in np.unique(arr) if i and objs.get(int(i), {}).get('is_thing')]
        for i in ids:
            m = arr == i; out[m] = (0.5 * np.array(col('gt%d' % i)) + 0.5 * b[m]).astype(np.uint8)
        im = Image.fromarray(out); d = ImageDraw.Draw(im)
        for i in ids:
            ys, xs = np.nonzero(arr == i); d.text((xs.min() + 1, ys.min() + 1), f"{i} {objs[i]['category'][:9]}", fill=col('gt%d' % i), font=FONT, stroke_width=2, stroke_fill=(0, 0, 0))
        d.rectangle([0, 0, 250, 16], fill=(0, 0, 0)); d.text((3, 1), f'GT masks frame {f}: {len(ids)} things', fill=(255, 255, 255), font=FONT)
        return im

    # Sample only frames that carry predicted masks (with SAM2 stride > 1 the others are empty).
    tracked = sorted(f for f in tracks if f < nf)
    picks = ([tracked[int(i)] for i in np.linspace(0, len(tracked) - 1, 4)] if tracked
             else [int(x) for x in np.linspace(0, nf - 1, 4)])
    rows = [(pred_img(f), gt_img(f)) for f in picks]; W, H = rows[0][0].size
    sh = Image.new('RGB', (2 * W + 6, len(rows) * (H + 4)), (30, 30, 30))
    for i, (p, q) in enumerate(rows): sh.paste(p, (0, i * (H + 4))); sh.paste(q, (W + 6, i * (H + 4)))
    sh.resize((sh.width * 3 // 4, sh.height * 3 // 4)).save(V / 'masks_sample_frames.jpg', quality=90)

    W, H = Image.open(frames[0]).size; Wm, Hm = (2 * W + 4) // 2 * 2, H // 2 * 2
    wr = imageio_ffmpeg.write_frames(str(V / 'masks_pred_vs_gt.mp4'), (Wm, Hm), fps=fps, codec='libx264', quality=7,
                                     macro_block_size=2, pix_fmt_in='rgb24', pix_fmt_out='yuv420p'); wr.send(None)
    res = {}
    for f in range(nf):
        pi, gi = np.array(pred_img(f)), np.array(gt_img(f))
        cv = np.zeros((Hm, Wm, 3), np.uint8); cv[:H, :W] = pi; cv[:H, W + 4:2 * W + 4] = gi; wr.send(cv)
        arr = gt_arr(f)
        for i in np.unique(arr):
            i = int(i)
            if not i or not objs.get(i, {}).get('is_thing'): continue
            gm = arr == i; best = 0.0
            for tid, lab, m in tracks.get(f, []):
                u = np.logical_or(m, gm).sum(); best = max(best, np.logical_and(m, gm).sum() / u if u else 0)
            res.setdefault(i, []).append(best)
    wr.close()
    stats = {str(i): dict(category=objs[i]['category'], frames=len(v), mean_iou=float(np.mean(v)),
                          median_iou=float(np.median(v)), frac_ge_0_5=float((np.array(v) >= .5).mean()))
             for i, v in sorted(res.items())}
    json.dump(dict(video_id=a.video_id, frames_compared=nf, per_gt_object_best_mask_iou=stats,
                   note='diagnostic only; GT is never used by the system'), open(V / 'mask_iou_diagnostic.json', 'w'), indent=2)
    print('wrote', sorted(p.name for p in V.iterdir()))


main()
