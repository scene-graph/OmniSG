#!/usr/bin/env python
"""Pack finished point-cloud eval runs into a human-annotation bundle (nodes + relations).

  python scripts/pack_pc_annotation.py --out <bundle dir> <run dir> [<run dir> ...]

<run dir> = the job folder holding config.json, steps.json, scene_graph.json and 3d/.
Per scene (<bundle>/<run id>/):
  nodes/NNN_<label>_views.jpg      14-view mosaic per final instance, member SAM3 masks highlighted
  nodes_annotation.csv             one row per instance (blank columns to fill)
  pairs/<pair_id>_<A>__<B>.jpg     the relation-view montage (1-3 views, red=A, blue=B) per pair with a view
  pairs_annotation.csv             one row per selected candidate pair: all predicted relations, image, source
  relations_annotation.csv         one row per scene-graph triple (blank columns to fill)
  vlm_batches/                     batch images sent to the VLM + per-batch prompts/responses (batch_*.json)
  masks/                           SAM3 masks (png), backprojected_candidates.json/.npz, final_instances.json/.npz,
                                   fusion_pairs.json, view_nodes.json, rendered views, camera_poses.json
  scene_graph.json, config.json, steps.json, llm_calls/, llm_calls_source_discovery/, rerun_source.json
"""
import argparse
import collections
import csv
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def slug(text):
    return re.sub(r'[^A-Za-z0-9]+', '_', str(text)).strip('_') or 'object'


def pack(run: Path, out: Path):
    d3 = run / '3d'; nf = d3 / 'node_first'; rp = d3 / 'relation_prediction'
    dst = out / run.name
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for name in ('scene_graph.json', 'config.json', 'steps.json', 'rerun_source.json'):
        if (run / name).exists():
            shutil.copy(run / name, dst / name)
    for name in ('llm_calls', 'llm_calls_source_discovery'):
        if (run / name).exists():
            shutil.copytree(run / name, dst / name)

    # masks + fusion data
    m = dst / 'masks'; m.mkdir()
    shutil.copytree(nf / 'masks', m / 'sam3_masks')
    for name in ('backprojected_candidates.json', 'backprojected_candidates.npz', 'final_instances.json',
                 'final_instances.npz', 'fusion_pairs.json', 'view_nodes.json'):
        if (nf / name).exists():
            shutil.copy(nf / name, m / name)
    (m / 'views').mkdir()
    for p in sorted(d3.glob('view_*')):
        if p.suffix in ('.jpg', '.png'):
            shutil.copy(p, m / 'views' / p.name)
    if (d3 / 'camera_poses.json').exists():
        shutil.copy(d3 / 'camera_poses.json', m / 'camera_poses.json')

    # node mosaics (same renderer as the earlier fusion annotation pack)
    subprocess.run([sys.executable, str(ROOT / 'scripts/viz_pc_instance_views.py'), '--run-3d', str(d3),
                    '--variant-dir', str(d3), '--out', str(dst / 'nodes')], check=True,
                   stdout=subprocess.DEVNULL)
    cands = {c['candidate_id']: c for c in json.loads((nf / 'backprojected_candidates.json').read_text())['candidates']}
    insts = json.loads((nf / 'final_instances.json').read_text())['instances']
    images = {p.name.split('_')[0]: p.name for p in (dst / 'nodes').glob('*_views.jpg')}
    with open(dst / 'nodes_annotation.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['scene', 'node', 'label', 'votes', 'points', 'n_views', 'member_labels', 'image',
                    'verdict', 'n_real_objects', 'correct_label', 'notes'])
        for i in insts:
            ms = [cands[o] for o in i['observations'] if o in cands]
            ml = '; '.join(f'{k}x{v}' for k, v in collections.Counter(c['label'] for c in ms).most_common())
            w.writerow([run.name, f"n{i['id']}", i['label'], i['votes'], i['point_count'], len({c['view'] for c in ms}),
                        ml, 'nodes/' + images.get(f"{i['id']:03d}", ''), '', '', '', ''])

    # pair images + relations
    labels = {f"n{i['id']}": i['label'] for i in insts}
    pv = json.loads((rp / 'pair_views.json').read_text())
    scores = json.loads((rp / 'physical_pair_scores.json').read_text())
    (dst / 'pairs').mkdir()
    pair_image = {}
    for v in pv['views']:
        name = f"{v['task_id']}_{slug(labels[v['node_a']])}__{slug(labels[v['node_b']])}.jpg"
        shutil.copy(v['image'], dst / 'pairs' / name)
        pair_image[v['task_id']] = 'pairs/' + name
    vlm = json.loads((rp / 'vlm_results.json').read_text())['results'] if (rp / 'vlm_results.json').exists() else []
    vlm_by_pair = {r['task_id']: r for r in vlm}
    graph = json.loads((run / 'scene_graph.json').read_text())
    by_pair = collections.defaultdict(list)
    for e in graph['edges']:
        key = '__'.join(sorted([e['subject'], e['object']], key=lambda x: int(x[1:])))
        by_pair[key].append(e)
    with open(dst / 'pairs_annotation.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['scene', 'pair_id', 'A', 'A_label', 'B', 'B_label', 'physical_score', 'has_view', 'image',
                    'vlm_status', 'predicted_relations', 'relation_source', 'verdict', 'correct_relations', 'notes'])
        for r in scores['pairs']:
            if not r['selected']:
                continue
            pid = r['pair_id']; a, b = r['node_a'], r['node_b']
            edges = by_pair.get('__'.join(sorted([a, b], key=lambda x: int(x[1:]))), [])
            rel = '; '.join(f"{e['subject']}({labels[e['subject']]}) {e['predicate']} {e['object']}({labels[e['object']]})"
                            for e in edges)
            src = '; '.join(sorted({(e.get('evidence') or {}).get('source', '') for e in edges}))
            w.writerow([run.name, pid, a, labels[a], b, labels[b], round(float(r.get('score', 0)), 3),
                        pid in pair_image, pair_image.get(pid, ''), (vlm_by_pair.get(pid) or {}).get('status', 'no_view'),
                        rel, src, '', '', ''])
    with open(dst / 'relations_annotation.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['scene', 'edge', 'subject', 'subject_label', 'predicate', 'object', 'object_label', 'confidence',
                    'source', 'pair_image', 'verdict', 'correct_predicate', 'notes'])
        for e in graph['edges']:
            key = '__'.join(sorted([e['subject'], e['object']], key=lambda x: int(x[1:])))
            w.writerow([run.name, e['id'], e['subject'], labels[e['subject']], e['predicate'], e['object'],
                        labels[e['object']], round(float(e['confidence']), 3), (e.get('evidence') or {}).get('source', ''),
                        pair_image.get(key, ''), '', '', ''])

    # VLM batches (images + prompts/responses)
    (dst / 'vlm_batches').mkdir()
    for p in sorted(rp.glob('batch_*')):
        shutil.copy(p, dst / 'vlm_batches' / p.name)
    for name in ('combined_relations.json', 'geometric_fallback.json', 'pair_views.json', 'physical_pair_scores.json',
                 'vlm_results.json', 'summary.json'):
        if (rp / name).exists():
            shutil.copy(rp / name, dst / 'vlm_batches' / name)
    return {'scene': run.name, 'nodes': len(insts), 'edges': len(graph['edges']),
            'selected_pairs': sum(r['selected'] for r in scores['pairs']), 'pairs_with_view': len(pair_image),
            'vlm_edges': sum((e.get('evidence') or {}).get('source') == 'vlm' for e in graph['edges'])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = [pack(r.resolve(), a.out) for r in a.runs]
    (a.out / 'summary.json').write_text(json.dumps(rows, indent=2))
    for r in rows:
        print(r)


if __name__ == '__main__':
    main()
