#!/usr/bin/env python
"""Render the relationship views a camera-selection variant picks, for every selected pair.

Uses the pipeline's own relationship_pair_image (same montage + subject/object boxes the
VLM sees) on a finished run's instances; no VLM calls.

  python scripts/render_relation_views.py <run dir> --out <dir> [--set key=value ...]

<run dir> holds config.json and 3d/. --set overrides pointcloud.relationship_view_selection
keys (values parsed as JSON). Writes <out>/ok/NNN_pair_<a>_<b>_<labelA>__<labelB>.jpg, a
list of failed pairs with their rejection stage in <out>/index.json.
"""
import argparse
import collections
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omnisg.core.context import PipelineContext  # noqa: E402
from omnisg.operators.pc_ingest import pc_load  # noqa: E402
from omnisg.vision.relationship_views import relationship_pair_image  # noqa: E402

ORDER = ['outside_scene_bounds', 'insufficient_clearance', 'inside_closed_geometry', 'frustum_clipping',
         'empty_reference_mask', 'small_projected_object', 'insufficient_visibility', 'small_visible_object']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--set', action='append', default=[])
    ap.add_argument('--instances', type=Path, default=None,
                    help='node_first dir (final_instances.json/.npz) to use instead of the run\'s own; '
                         'pairs are re-scored and re-selected as the relation stage does')
    ap.add_argument('--batches', action='store_true',
                    help='also compose the 6-pair VLM batch images + prompts exactly as the relation stage')
    a = ap.parse_args()
    config = json.loads((a.run / 'config.json').read_text())
    sel = config['pointcloud']['relationship_view_selection']
    for item in a.set:
        k, v = item.split('=', 1)
        sel[k] = json.loads(v)
    sel['debug'] = True
    d3 = a.run / '3d'
    source = json.loads((a.run.parent / 'summary.json').read_text())[0]['source']
    work = a.out / '_work'
    ctx = PipelineContext(modality='pointcloud', source_file=source, config=config,
                          state={'pc_dir': str(work)})
    ctx = pc_load(ctx)
    nf = a.instances or d3 / 'node_first'
    meta = json.loads((nf / 'final_instances.json').read_text())['instances']
    z = np.load(nf / 'final_instances.npz')
    ctx.state['instances'] = [{**m, 'point_idx': z[f'instance_{i:04d}'].astype(np.int64)}
                              for i, m in enumerate(meta)]
    owner = np.full(len(ctx.state['pc']['points']), -1, dtype=np.int32)
    for i, inst in enumerate(ctx.state['instances']):
        owner[inst['point_idx']] = i
    ctx.state['instance_of_point'] = owner  # needed by the pair crop (as set by fusion)
    if a.instances:
        from omnisg.vision.pc_pair_scoring import score_instance_pairs, select_instance_pairs
        pcfg = config['pointcloud']; rel = pcfg.get('relationship_prediction') or {}
        scores = score_instance_pairs(ctx.state['pc']['points'], ctx.state['instances'],
                                      pcfg.get('physical_pair_scoring'))
        select_instance_pairs(scores, float(rel.get('score_threshold', .5)), rel.get('top_k_per_node'))
    else:
        scores = json.loads((d3 / 'relation_prediction' / 'physical_pair_scores.json').read_text())
    pairs = [(int(r['node_a'][1:]), int(r['node_b'][1:])) for r in scores['pairs'] if r['selected']]
    (a.out / 'ok').mkdir(parents=True, exist_ok=True)
    rows, stages = [], collections.Counter()
    for k, (i, j) in enumerate(pairs):
        path = relationship_pair_image(ctx, i, j)
        li, lj = meta[i]['label'], meta[j]['label']
        row = {'pair': [i, j], 'labels': [li, lj]}
        if path:
            row['pair_id'] = next(r['pair_id'] for r in scores['pairs']
                                  if (int(r['node_a'][1:]), int(r['node_b'][1:])) == (i, j))
            name = f"{k:03d}_pair_{i}_{j}_{re.sub('[^A-Za-z0-9]+', '_', li)}__{re.sub('[^A-Za-z0-9]+', '_', lj)}.jpg"
            shutil.copy(path, a.out / 'ok' / name)
            row.update(status='ok', image=f'ok/{name}')
            stages['ok'] += 1
        else:
            rep = ctx.state['relationship_view_reports'][f'{i}_{j}']
            rows_ = rep.get('candidates', [])
            reasons = {r.get('rejection_reason') for r in rows_} - {None}
            if rep.get('selected'):
                stage = 'valid_pose_but_crop_failed'
            elif reasons:
                stage = max(reasons, key=ORDER.index)
            else:
                stage = rep.get('limitation') or 'no_candidates'
            row.update(status='failed', stage=stage)
            stages[stage] += 1
        rows.append(row)
        print(k, row.get('image') or row.get('stage'), flush=True)
    if a.batches:
        compose_batches(a.out, config, meta, [r for r in rows if r['status'] == 'ok'])
    (a.out / 'index.json').write_text(json.dumps({'run': str(a.run), 'overrides': a.set,
        'summary': dict(stages), 'pairs': rows}, indent=2, ensure_ascii=False))
    shutil.rmtree(work / 'relationship_views', ignore_errors=True)
    print(dict(stages))


def compose_batches(out, config, meta, ok_rows):
    """Same canvas + prompt construction as pc_relation_pipeline / image_relation_batch (no VLM call)."""
    import math
    from PIL import Image, ImageDraw
    from omnisg.operators.image_relation_batch import EDGE_BATCH_SYSTEM
    settings = config['pointcloud'].get('relationship_prediction') or {}
    capacity = int(settings.get('pairs_per_batch', 6))
    bdir = out / 'vlm_batches'; bdir.mkdir(exist_ok=True)
    for start in range(0, len(ok_rows), capacity):
        group = ok_rows[start:start + capacity]
        images = []
        for row in group:
            with Image.open(out / row['image']) as im:
                images.append(im.convert('RGB'))
        width = max(im.width for im in images); height = max(im.height for im in images) + 40
        columns = min(2, len(group))
        canvas = Image.new('RGB', (columns * width, math.ceil(len(group) / columns) * height), 'white')
        draw = ImageDraw.Draw(canvas); pairs = []
        for k, (row, im) in enumerate(zip(group, images)):
            x, y = (k % columns) * width, (k // columns) * height
            draw.text((x + 8, y + 10), f"Panel {k + 1} | PAIR {row['pair_id']}", fill='black')
            canvas.paste(im, (x, y + 40))
            i, j = row['pair']
            pairs.append({'pair_id': row['pair_id'], 'panel_id': k + 1, 'A': f'n{i}', 'B': f'n{j}',
                          'A_label': meta[i].get('label') or 'object', 'B_label': meta[j].get('label') or 'object'})
        ident = f'batch_{start // capacity:03d}'
        canvas.save(bdir / f'{ident}.jpg', quality=95)
        payload = {'task': 'predict_relation_batch', 'batch_id': ident, 'pairs': pairs}
        (bdir / f'{ident}_prompt.json').write_text(json.dumps(
            {'system_prompt': EDGE_BATCH_SYSTEM, 'user_prompt': json.dumps(payload, ensure_ascii=False, indent=2),
             'images': [f'{ident}.jpg']}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
