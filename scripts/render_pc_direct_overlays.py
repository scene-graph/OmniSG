#!/usr/bin/env python
"""Annotation overlays for the 3D GPT-direct baseline (B1): one image per rendered view with every node box
present in that view, labelled '<node id> <label>' (fixed colour per node), plus a sheet of all views.

  python scripts/render_pc_direct_overlays.py --run-dir <runs>/<ds>/<scene>/<id> [--out <dir>]
"""
import argparse
import colorsys
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def font(size):
    for p in ['/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf', 'DejaVuSans-Bold.ttf']:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--out')
    a = ap.parse_args()
    run = Path(a.run_dir)
    out = Path(a.out) if a.out else run / 'overlays'
    out.mkdir(parents=True, exist_ok=True)
    g = json.loads((run / 'scene_graph.json').read_text())
    vb = json.loads((run / '3d' / 'direct_view_boxes.json').read_text())
    label = {n['id']: n['label'] for n in g['nodes']}
    col = {n['id']: tuple(int(255 * c) for c in colorsys.hsv_to_rgb((i * 0.61803) % 1, .9, 1))
           for i, n in enumerate(g['nodes'])}
    ft = font(15)
    tiles = []
    for v in vb['views']:
        p = Path(v['path'])
        p = p if p.exists() else run / '3d' / p.name
        im = Image.open(p).convert('RGB')
        dr = ImageDraw.Draw(im)
        for nid, boxes in vb['nodes'].items():
            for b in boxes:
                if b['view'] != v['name']:
                    continue
                x, y, w, h = b['bbox_xywh']
                dr.rectangle((x, y, x + w, y + h), outline=col[nid], width=3)
                text = f'{nid} {label[nid]}'
                tw = dr.textbbox((0, 0), text, font=ft)[2]
                ty = max(0, y - 18)
                dr.rectangle((x, ty, x + tw + 6, ty + 18), fill=col[nid])
                dr.text((x + 3, ty + 1), text, font=ft, fill=(0, 0, 0))
        dr.rectangle((0, 0, 260, 24), fill=(0, 0, 0))
        dr.text((6, 3), f"view {v['index']}: {v['name']}", font=font(17), fill=(255, 255, 255))
        im.save(out / f"view_{v['index']:02d}_{v['name']}.jpg", quality=92)
        tiles.append(im.resize((512, 512)))
    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new('RGB', (cols * 512, rows * 512), 'white')
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * 512, (i // cols) * 512))
    sheet.save(out / 'sheet.jpg', quality=90)
    print(out, len(tiles))


if __name__ == '__main__':
    main()
