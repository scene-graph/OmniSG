"""Per fused 3D instance: 14-view mosaic with the 2D SAM3 masks of every member candidate highlighted.

Shows which view observations were fused into the instance (one colour per member; views without a member are dimmed).
Usage: python scripts/viz_pc_instance_views.py --run-3d <run>/3d --variant-dir <variant> --out <dir>
Candidates/masks come from <run>/3d/node_first/backprojected_candidates.json (+ masks/); membership from
<variant>/node_first/final_instances.json (observations = candidate_ids).
"""
import argparse, json, re
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

VIEWS = [f'overview_{i}' for i in range(4)] + ['top_down', 'ceiling_up'] + [f'auxiliary_{i}' for i in range(4)] + [f'detail_{i}' for i in range(4)]
PAL = [(255, 40, 40), (40, 200, 255), (255, 210, 0), (60, 230, 60), (0, 110, 255), (255, 140, 0), (140, 90, 255), (0, 255, 180)]
T = 384


def font(sz):
    for p in ['/usr/share/fonts/dejavu/DejaVuSans.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']:
        if Path(p).exists():
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def local(path, run3d):  # recorded absolute paths point at the scratch copy; resolve inside run3d
    p = Path(path); q = run3d / p.relative_to(p.parents[len(p.parents) - 1]) if False else None
    for cand in [run3d / 'node_first' / 'masks' / p.name, run3d / p.name, p]:
        if cand.exists():
            return cand
    return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--run-3d', required=True); ap.add_argument('--variant-dir', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); r3 = Path(a.run_3d); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cands = {c['candidate_id']: c for c in json.loads((r3 / 'node_first/backprojected_candidates.json').read_text())['candidates']}
    insts = json.loads((Path(a.variant_dir) / 'node_first/final_instances.json').read_text())['instances']
    base = {}
    for v in VIEWS:  # ScanNet++ runs save .jpg views, 3DSSG (textured_uv) runs save .png
        for ext in ('jpg', 'png'):
            if (r3 / f'view_{v}.{ext}').exists():
                base[v] = Image.open(r3 / f'view_{v}.{ext}').convert('RGB'); break
    f1, f2 = font(15), font(20); maskcache = {}
    for inst in insts:
        members = [cands[o] for o in inst.get('observations', []) if o in cands]
        colour = {m['candidate_id']: PAL[i % len(PAL)] for i, m in enumerate(members)}
        canvas = Image.new('RGB', (4 * T, 4 * T), (30, 30, 30)); dr = ImageDraw.Draw(canvas)
        for k, v in enumerate(VIEWS):
            im = base.get(v); x0, y0 = (k % 4) * T, (k // 4) * T
            if im is None:
                continue
            arr = np.asarray(im).astype(np.float32); mv = [m for m in members if m['view'] == v]
            if not mv:
                arr *= 0.35
            for m in mv:
                mp = local(m['mask_path'], r3)
                if mp is None:
                    continue
                if mp not in maskcache:
                    maskcache[mp] = np.asarray(Image.open(mp).convert('L')) > 127
                mk = maskcache[mp]
                if mk.shape != arr.shape[:2]:
                    mk = np.asarray(Image.fromarray(mk.astype(np.uint8) * 255).resize(arr.shape[1::-1])) > 127
                c = np.array(colour[m['candidate_id']], np.float32); arr[mk] = arr[mk] * 0.4 + c * 0.6
                # contour
                e = mk & ~(np.roll(mk, 1, 0) & np.roll(mk, -1, 0) & np.roll(mk, 1, 1) & np.roll(mk, -1, 1)); arr[e] = c
            tile = Image.fromarray(arr.clip(0, 255).astype(np.uint8)).resize((T, T)); canvas.paste(tile, (x0, y0)); d2 = ImageDraw.Draw(canvas)
            d2.rectangle([x0, y0, x0 + T - 1, y0 + 20 + 18 * len(mv)], fill=(0, 0, 0))
            d2.text((x0 + 4, y0 + 2), v + ('' if mv else '  (no member)'), font=f1, fill=(255, 255, 255))
            for i, m in enumerate(mv):
                d2.text((x0 + 4, y0 + 20 + 18 * i), f"{m['label']}  s={m.get('mask_score', 0):.2f}  pts={m.get('point_count')}", font=f1, fill=colour[m['candidate_id']])
            d2.rectangle([x0, y0, x0 + T - 1, y0 + T - 1], outline=(80, 80, 80))
        x0, y0 = 2 * T, 3 * T; lines = [f"#{inst['id']}  {inst.get('label')}", f"3D points: {inst.get('point_count')}   votes: {inst.get('votes')}",
            f"confidence: {inst.get('confidence', 0):.2f}   raw: {inst.get('raw_label')}", f"members: {len(members)} in {len({m['view'] for m in members})} views", '']
        lines += [f"{m['view']}: {m['label']}" for m in members][:12]
        for i, s in enumerate(lines):
            dr.text((x0 + 10, y0 + 8 + 24 * i), s, font=f2 if i < 4 else f1, fill=colour[members[i - 5]['candidate_id']] if i >= 5 else (255, 255, 255))
        name = f"{inst['id']:03d}_{re.sub(r'[^A-Za-z0-9]+', '_', inst.get('label') or '?').strip('_')}_views.jpg"
        canvas.save(out / name, quality=85)
    print(out, len(insts))


if __name__ == '__main__':
    main()
