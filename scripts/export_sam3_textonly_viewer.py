"""Export the image node-first + SAM3 text-only run (50 VG150 images) as an offline HTML viewer + raw data package.

Usage: python scripts/export_sam3_textonly_viewer.py --run outputs/paper_eval_20261107/image/node_first_sam3_textonly \
           --out outputs/sam3_textonly_viewer_20261110
Reads only the run's own records (no GT). Writes index.html + data.js + images/ + verification/ + raw/ and a zip.
"""
from __future__ import annotations

import argparse, glob, json, os, shutil, zipfile
from collections import Counter
from PIL import Image


def box_key(b):
    return tuple(round(float(v), 2) for v in b) if b else None


def reason_of(g, s):
    if s.get('action') != 'fallback_vlm':
        return None
    if g.get('status') != 'grounded':
        return 'no_vlm_box'
    if s.get('instance_id'):
        return 'rejected'
    return 'no_match'


def export_image(run_dir, out, img_dir_name):
    iid = img_dir_name.replace('img_', '')
    rounds = sorted(glob.glob(os.path.join(run_dir, '02s_sam3', 'round_*')))
    last = rounds[-1]
    rname = os.path.basename(last)
    og = json.load(open(os.path.join(last, 'output_grounding.json')))
    # all SAM3 instances, by concept (cache = one entry per text concept)
    instances, by_box = [], {}
    for c in sorted(glob.glob(os.path.join(run_dir, '02s_sam3', 'cache', '*.json'))):
        j = json.load(open(c))
        for k, inst in enumerate(j.get('instances') or []):
            row = {'concept': j.get('label'), 'box': inst['bbox_xyxy'], 'score': round(inst.get('score') or 0, 3),
                   'mask': inst.get('mask_rle')}
            instances.append(row)
            by_box.setdefault(box_key(inst['bbox_xyxy']), row)
    # verification images of the last round: target id -> image file
    vimg = {}
    vreq_path = os.path.join(last, 'verification_requests.json')
    if os.path.exists(vreq_path):
        for b, req in enumerate(json.load(open(vreq_path)), start=1):
            src = os.path.join(last, 'verification_images', f'batch_{b:04d}.png')
            if not os.path.exists(src):
                continue
            rel = f'verification/{iid}/{rname}_batch_{b:04d}.png'
            os.makedirs(os.path.dirname(os.path.join(out, rel)), exist_ok=True)
            shutil.copy2(src, os.path.join(out, rel))
            for t in req.get('target_ids') or []:
                vimg[t] = rel
    cands = []
    for g in og:
        s = g.get('sam3') or {}
        v = s.get('verification') or {}
        sb = s.get('sam3_bbox_xyxy')
        inst = by_box.get(box_key(sb)) if sb else None
        cands.append({
            'tid': g.get('temp_id'), 'label': s.get('label') or g.get('label'),
            'expr': s.get('referring_expression') or '', 'action': s.get('action'), 'reason': reason_of(g, s),
            'vlm_box': s.get('vlm_bbox_xyxy') or (g.get('bbox_xyxy') if g.get('status') == 'grounded' else None),
            'sam3_box': sb, 'final_box': s.get('final_bbox_xyxy'),
            'score': None if s.get('sam3_score') is None else round(s['sam3_score'], 3),
            'iou': None if s.get('match_iou') is None else round(s['match_iou'], 3),
            'margin': None if s.get('match_margin') is None else round(s['match_margin'], 3),
            'verif': {'action': v.get('action'), 'conf': v.get('confidence'), 'reason': v.get('reason')} if v else None,
            'verif_img': vimg.get(g.get('temp_id')),
            'mask': inst['mask'] if inst else None,
            'ground_fail': g.get('failure_reason') if g.get('status') != 'grounded' else None,
        })
    # final scene graph + node -> SAM3 action via lineage
    sg = json.load(open(os.path.join(run_dir, 'scene_graph.json')))
    lin = json.load(open(os.path.join(run_dir, '03_node_lineage.json')))['data']
    node_action = {}
    for e in lin:
        a = ((e.get('evidence') or {}).get('sam3') or {}).get('action')
        for n in e.get('output_nodes') or []:
            node_action[n] = a
    nodes = []
    for n in sg['nodes']:
        gr = n.get('grounding') or {}
        b = gr.get('bbox')
        nodes.append({'id': n['id'], 'label': n['label'], 'expr': n.get('referring_expression') or '',
                      'box': [b[0], b[1], b[0] + b[2], b[1] + b[3]] if b else None, 'mask': gr.get('mask_rle'),
                      'action': node_action.get(n['id'])})
    edges = [{'s': e['subject'], 'p': e['predicate'], 'o': e['object']} for e in sg['edges']]
    # image
    im = Image.open(os.path.join(run_dir, 'source_oriented.png')).convert('RGB')
    im.save(os.path.join(out, 'images', f'{iid}.jpg'), quality=90)
    # raw records
    raw = os.path.join(out, 'raw', iid)
    os.makedirs(raw, exist_ok=True)
    for f in ['scene_graph.json', '03_node_lineage.json', 'manifest.json', 'status.json', 'timing.json']:
        if os.path.exists(os.path.join(run_dir, f)):
            shutil.copy2(os.path.join(run_dir, f), raw)
    shutil.copytree(os.path.join(run_dir, '02s_sam3'), os.path.join(raw, '02s_sam3'), dirs_exist_ok=True)
    cnt = Counter(c['action'] for c in cands)
    rc = Counter(c['reason'] for c in cands if c['reason'])
    return {'id': iid, 'w': im.size[0], 'h': im.size[1], 'round': rname, 'n_rounds': len(rounds),
            'counts': dict(cnt), 'reasons': dict(rc), 'cands': cands, 'instances': instances,
            'nodes': nodes, 'edges': edges}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = a.out
    if os.path.exists(out):
        raise SystemExit(f'{out} exists; refusing to overwrite')
    os.makedirs(os.path.join(out, 'images'))
    runs = sorted(d for d in os.listdir(os.path.join(a.run, 'runs')) if d.startswith('img_'))
    images = [export_image(os.path.join(a.run, 'runs', d), out, d) for d in runs]
    tot, rs = Counter(), Counter()
    for i in images:
        tot.update(i['counts']); rs.update(i['reasons'])
    stats = json.load(open(os.path.join(a.run, 'sam3_action_stats.json')))
    assert dict(tot) == stats['actions'], (dict(tot), stats['actions'])
    data = {'title': 'Node-first + SAM3 text-only, 50 VG150 images', 'stats': stats,
            'totals': dict(tot), 'reasons': dict(rs), 'images': images}
    with open(os.path.join(out, 'data.js'), 'w') as f:
        f.write('window.DATA = ')
        json.dump(data, f, ensure_ascii=False, separators=(',', ':'))
        f.write(';\n')
    shutil.copy2(os.path.join(os.path.dirname(__file__), 'sam3_textonly_viewer.html'), os.path.join(out, 'index.html'))
    for f in ['sam3_action_stats.json', 'config_used.yaml']:
        shutil.copy2(os.path.join(a.run, f), os.path.join(out, 'raw', f))
    zp = out.rstrip('/') + '.zip'
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
        for dp, _, fs in os.walk(out):
            for fn in fs:
                p = os.path.join(dp, fn)
                z.write(p, os.path.join(os.path.basename(out), os.path.relpath(p, out)))
    print(json.dumps({'images': len(images), 'totals': dict(tot), 'reasons': dict(rs), 'zip': zp,
                      'zip_mb': round(os.path.getsize(zp) / 1e6, 1)}))


if __name__ == '__main__':
    main()
