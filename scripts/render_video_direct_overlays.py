"""Annotation overlays for keyframe-level video graphs (B1 GPT-direct): one image per keyframe with every
node box present in that keyframe, labelled '<node id> <label>' (colour fixed per node).
Usage: python scripts/render_video_direct_overlays.py --run-dir <runs>/<vid>/<vid> [--out <dir>]
"""
import argparse, colorsys, json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def font(sz):
    for p in ['/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf', '/usr/share/fonts/dejavu/DejaVuSans.ttf']:
        if Path(p).exists():
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--run-dir', required=True); ap.add_argument('--out'); a = ap.parse_args()
    D = Path(a.run_dir); out = Path(a.out) if a.out else D / 'overlays'; out.mkdir(parents=True, exist_ok=True)
    g = json.loads((D / 'scene_graph.json').read_text())
    steps = json.loads((D / 'steps.json').read_text()); kfs = None
    for s in steps if isinstance(steps, list) else steps.get('steps', []):
        o = s.get('output') or {}
        if isinstance(o, dict) and o.get('keyframes'):
            kfs = o['keyframes']
    kdir = D / 'video' / 'keyframes'
    files = sorted(kdir.glob('kf_*.jpg'))
    if kfs is None:
        kfs = [{'index': i, 'frame': None, 'time': None} for i in range(len(files))]
    col = {n['id']: tuple(int(255 * c) for c in colorsys.hsv_to_rgb((i * 0.61803) % 1, .9, 1)) for i, n in enumerate(g['nodes'])}
    for kf, f in zip(kfs, files):
        im = Image.open(f).convert('RGB'); s = 1280 / max(im.size) if max(im.size) > 1280 else 1.0
        if s != 1.0:
            im = im.resize((round(im.width * s), round(im.height * s)))
        dr = ImageDraw.Draw(im); ft = font(max(12, im.width // 70))
        for n in g['nodes']:
            for r in (n.get('grounding') or {}).get('track', []):
                if r['frame'] != kf['frame']:
                    continue
                x, y, w, h = [v * s for v in r['bbox']]; c = col[n['id']]
                dr.rectangle([x, y, x + w, y + h], outline=c, width=3)
                t = f"{n['id']} {n['label']}"; tb = dr.textbbox((x, y), t, font=ft)
                ty = y - (tb[3] - tb[1]) - 4 if y - (tb[3] - tb[1]) - 4 > 0 else y + 2
                dr.rectangle([x, ty, x + tb[2] - tb[0] + 6, ty + tb[3] - tb[1] + 4], fill=(0, 0, 0))
                dr.text((x + 3, ty), t, font=ft, fill=c)
        hdr = f"keyframe {kf['index']}  frame {kf['frame']}  t={kf['time']}s"
        dr.rectangle([0, 0, len(hdr) * ft.size * 0.62, ft.size + 8], fill=(0, 0, 0)); dr.text((4, 2), hdr, font=ft, fill=(255, 255, 255))
        im.save(out / f"kf_{kf['index']:02d}.jpg", quality=88)
    print(out, len(files))


if __name__ == '__main__':
    main()
