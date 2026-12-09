#!/usr/bin/env python
"""Review sheets for pre-labelling a packed point-cloud annotation scene (see pack_pc_annotation.py).

  python scripts/build_pc_review_sheets.py <pack>/<scene> [--out <dir>]

nodes_XX.jpg : 10 nodes per sheet; per node up to 3 member SAM3 masks from different views (largest first), each a
               crop of the rendered view with the mask tinted red; header = node id, label, votes, points, member labels.
rels_XX.jpg  : 10 relations per sheet; VLM edges show the exact pair image the VLM saw (red = subject, blue = object);
               geometric edges show both nodes' member masks (red = subject, blue = object) in the view where both are
               largest, or one crop per node when they share no view.
"""
import argparse
import collections
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def font(size):
    for p in ('/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf', 'DejaVuSans-Bold.ttf'):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


F = font(17)


def fit(im, w, h, bg='white'):
    s = min(w / im.width, h / im.height)
    im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))))
    out = Image.new('RGB', (w, h), bg)
    out.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
    return out


class Scene:
    def __init__(self, d: Path):
        self.d = d
        self.cands = {c['candidate_id']: c for c in
                      json.loads((d / 'masks/backprojected_candidates.json').read_text())['candidates']}
        self.insts = json.loads((d / 'masks/final_instances.json').read_text())['instances']
        self.views = {p.stem[5:]: p for p in (d / 'masks/views').glob('view_*')}
        self._mask = {}

    def mask(self, cand):
        name = Path(cand['mask_path']).name
        if name not in self._mask:
            self._mask[name] = np.asarray(Image.open(self.d / 'masks/sam3_masks' / name).convert('L')) > 127
        return self._mask[name]

    def view(self, name):
        return np.asarray(Image.open(self.views[name]).convert('RGB')).astype(np.float32)

    def members(self, node_idx):
        ms = [self.cands[o] for o in self.insts[node_idx]['observations'] if o in self.cands]
        ms.sort(key=lambda c: -int(self.mask(c).sum()))
        return ms

    def crop(self, view, masks_colors, margin=.4, min_side=160):
        arr = self.view(view)
        union = np.zeros(arr.shape[:2], bool)
        for m, c in masks_colors:
            arr[m] = arr[m] * .5 + np.array(c, np.float32) * .5
            e = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
            arr[e] = c
            union |= m
        ys, xs = np.nonzero(union)
        h, w = union.shape
        if not len(xs):
            return Image.fromarray(arr.astype(np.uint8))
        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        side = max(min_side, (xs.max() - xs.min()) * (1 + margin), (ys.max() - ys.min()) * (1 + margin))
        x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        x1, y1 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
        return Image.fromarray(arr.astype(np.uint8)).crop((x0, y0, x1, y1))


def node_tile(sc: Scene, i, cell=256):
    inst = sc.insts[i]
    ms = sc.members(i)
    picked, seen = [], set()
    for c in ms:
        if c['view'] not in seen:
            picked.append(c); seen.add(c['view'])
        if len(picked) == 3:
            break
    tile = Image.new('RGB', (3 * cell, cell + 46), 'white')
    dr = ImageDraw.Draw(tile)
    ml = ', '.join(f'{k}x{v}' for k, v in collections.Counter(c['label'] for c in ms).most_common(4))
    dr.rectangle((0, 0, 3 * cell, 44), fill=(25, 25, 25))
    dr.text((6, 2), f"n{inst['id']} {inst['label']}  | votes {inst['votes']} | {inst['point_count']} pts", font=F, fill='white')
    dr.text((6, 23), f"members: {ml}"[:80], font=font(14), fill=(200, 200, 200))
    for k, c in enumerate(picked):
        t = fit(sc.crop(c['view'], [(sc.mask(c), (255, 0, 0))]), cell, cell)
        ImageDraw.Draw(t).text((4, cell - 20), f"{c['view']}: {c['label']}", font=font(13), fill=(0, 0, 255))
        tile.paste(t, (k * cell, 46))
    ImageDraw.Draw(tile).rectangle((0, 0, tile.width - 1, tile.height - 1), outline=(120, 120, 120), width=2)
    return tile


def rel_tile(sc: Scene, row, w=1000, h=300):
    tile = Image.new('RGB', (w, h + 40), 'white')
    dr = ImageDraw.Draw(tile)
    dr.rectangle((0, 0, w, 38), fill=(25, 25, 25))
    src = 'VLM' if row['source'] == 'vlm' else 'GEOM'
    dr.text((6, 9), f"{row['edge']} [{src}]  {row['subject']} {row['subject_label']}  --{row['predicate']}->  "
                    f"{row['object']} {row['object_label']}"[:95], font=F, fill='white')
    if row['pair_image']:
        body = fit(Image.open(sc.d / row['pair_image']).convert('RGB'), w, h)
    else:
        a, b = int(row['subject'][1:]), int(row['object'][1:])
        ma, mb = sc.members(a), sc.members(b)
        common = {}
        for ca in ma:
            for cb in mb:
                if ca['view'] == cb['view']:
                    score = min(sc.mask(ca).sum(), sc.mask(cb).sum())
                    if score > common.get(ca['view'], (0,))[0]:
                        common[ca['view']] = (score, ca, cb)
        if common:
            _, ca, cb = max(common.values(), key=lambda t: t[0])
            body = fit(sc.crop(ca['view'], [(sc.mask(cb), (0, 90, 255)), (sc.mask(ca), (255, 0, 0))], margin=.6), w, h)
        else:
            left = fit(sc.crop(ma[0]['view'], [(sc.mask(ma[0]), (255, 0, 0))]), w // 2, h) if ma else Image.new('RGB', (w // 2, h), 'white')
            right = fit(sc.crop(mb[0]['view'], [(sc.mask(mb[0]), (0, 90, 255))]), w // 2, h) if mb else Image.new('RGB', (w // 2, h), 'white')
            body = Image.new('RGB', (w, h), 'white'); body.paste(left, (0, 0)); body.paste(right, (w // 2, 0))
            ImageDraw.Draw(body).text((w // 2 + 4, 4), 'no shared view', font=font(14), fill=(200, 0, 0))
    tile.paste(body, (0, 40))
    ImageDraw.Draw(tile).rectangle((0, 0, w - 1, h + 39), outline=(120, 120, 120), width=2)
    return tile


def sheets(tiles, cols, out, prefix):
    for s in range(0, len(tiles), 10):
        group = tiles[s:s + 10]
        tw, th = group[0].size
        rows = (len(group) + cols - 1) // cols
        sheet = Image.new('RGB', (cols * tw, rows * th), 'white')
        for k, t in enumerate(group):
            sheet.paste(t, ((k % cols) * tw, (k // cols) * th))
        sheet.save(out / f'{prefix}_{s // 10:02d}.jpg', quality=88)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scene', type=Path)
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    sc = Scene(a.scene)
    out = a.out or a.scene / 'ai_prelabel' / 'review_sheets'
    out.mkdir(parents=True, exist_ok=True)
    sheets([node_tile(sc, i) for i in range(len(sc.insts))], 2, out, 'nodes')
    rows = list(csv.DictReader(open(a.scene / 'relations_annotation.csv')))
    sheets([rel_tile(sc, r) for r in rows], 2, out, 'rels')
    print(out, len(sc.insts), 'nodes', len(rows), 'relations')


if __name__ == '__main__':
    main()
