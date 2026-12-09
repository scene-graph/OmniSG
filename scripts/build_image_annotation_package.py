"""Build an offline annotation package (HTML tool + data + blank CSV templates) for image eval conditions.

Usage: python scripts/build_image_annotation_package.py --root outputs/paper_eval_20261107/image \
         --out outputs/image_annotation_20261110/annotation_tool
Conditions: triplet_first (SAM3 off), triplet_first_sam3 (SAM3 on), node_first_sam3_textonly.
Fields/enums are identical to the node-first 50 annotation (node_first_50/node_annotation_package and
human_annotation_relations), so results are directly comparable. No GT is included.
"""
from __future__ import annotations

import argparse, csv, glob, json, os, shutil
from PIL import Image, ImageOps

CONDITIONS = [
    ('triplet_first', 'Triplet-first baseline, SAM3 off', 'triplet_first/runs'),
    ('triplet_first_sam3', 'Triplet-first baseline, SAM3 on', 'triplet_first_sam3/runs'),
    ('node_first_sam3_textonly', 'Node-first + SAM3 text-only', 'node_first_sam3_textonly/runs'),
]
NODE_COLS = ['image_id', 'node_id', 'refined_bbox_quality', 'existence', 'category_correctness', 'instance_identity', 'notes']
REL_COLS = ['annotation_key', 'image_id', 'edge_id', 'subject_correctness', 'object_correctness', 'predicate_correctness',
            'direction_correctness', 'visual_evidence', 'overall_validity', 'notes']


def xyxy(b):
    return [round(b[0], 2), round(b[1], 2), round(b[0] + b[2], 2), round(b[1] + b[3], 2)] if b else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = a.out
    if os.path.exists(out):
        raise SystemExit(f'{out} exists; refusing to overwrite')
    os.makedirs(os.path.join(out, 'images'))
    os.makedirs(os.path.join(out, 'templates'))
    sizes, conds = {}, []
    for key, title, rel in CONDITIONS:
        images, n_nodes, n_edges = [], 0, 0
        for d in sorted(glob.glob(os.path.join(a.root, rel, 'img_*'))):
            sg = json.load(open(os.path.join(d, 'scene_graph.json')))
            iid = os.path.basename(d).replace('img_', '')
            if iid not in sizes:
                im = ImageOps.exif_transpose(Image.open(sg['meta']['source_file'])).convert('RGB')
                im.save(os.path.join(out, 'images', f'{iid}.jpg'), quality=92)
                sizes[iid] = im.size
            nodes = []
            for n in sg['nodes']:
                g = n.get('grounding') or {}
                nodes.append({'id': n['id'], 'label': n['label'], 'raw': n.get('raw_label') or '',
                              'expr': n.get('referring_expression') or '', 'attrs': n.get('attributes') or [],
                              'box': xyxy(g.get('bbox')), 'mask': g.get('mask_rle')})
            edges = [{'id': e['id'], 'key': f"{iid}/{key}/{e['id']}", 's': e['subject'], 'p': e['predicate'],
                      'o': e['object']} for e in sg['edges']]
            n_nodes += len(nodes); n_edges += len(edges)
            images.append({'id': iid, 'w': sizes[iid][0], 'h': sizes[iid][1], 'nodes': nodes, 'edges': edges})
        conds.append({'key': key, 'title': title, 'images': images, 'n_nodes': n_nodes, 'n_edges': n_edges})
        # blank templates + predictions (spreadsheet route)
        with open(os.path.join(out, 'templates', f'{key}_node_annotation_template.csv'), 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.writer(f); w.writerow(NODE_COLS)
            for im in images:
                for n in im['nodes']:
                    w.writerow([im['id'], n['id']] + [''] * 5)
        with open(os.path.join(out, 'templates', f'{key}_relation_annotation_template.csv'), 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.writer(f); w.writerow(REL_COLS)
            for im in images:
                for e in im['edges']:
                    w.writerow([e['key'], im['id'], e['id']] + [''] * 7)
        pred = {'condition': key, 'coordinate_format': 'original_image_pixel_xyxy', 'images': [
            {'image_id': im['id'], 'image_file': f"images/{im['id']}.jpg", 'width': im['w'], 'height': im['h'],
             'nodes': [{k: n[k] for k in ('id', 'label', 'box')} for n in im['nodes']],
             'edges': [{k: e[k] for k in ('key', 'id', 's', 'p', 'o')} for e in im['edges']]} for im in images]}
        json.dump(pred, open(os.path.join(out, 'templates', f'{key}_predictions.json'), 'w'), ensure_ascii=False, indent=1)
        print(key, len(images), 'images', n_nodes, 'nodes', n_edges, 'edges')
    ids = [sorted(im['id'] for im in c['images']) for c in conds]
    assert all(x == ids[0] and len(x) == 50 for x in ids), 'conditions must cover the same 50 images'
    with open(os.path.join(out, 'data.js'), 'w') as f:
        f.write('window.ANN = ')
        json.dump({'package': 'image_annotation_20261110', 'node_cols': NODE_COLS, 'rel_cols': REL_COLS, 'conditions': conds},
                  f, ensure_ascii=False, separators=(',', ':'))
        f.write(';\n')
    here = os.path.dirname(os.path.abspath(__file__))
    shutil.copy2(os.path.join(here, 'image_annotation_tool.html'), os.path.join(out, 'index.html'))
    for src, dst in [('node_first_50/node_annotation_package/标注说明.md', '节点标注说明_原版.md'),
                     ('node_first_50/human_annotation_relations/标注说明.md', '关系标注说明_原版.md')]:
        shutil.copy2(os.path.join(a.root, src), os.path.join(out, dst))


if __name__ == '__main__':
    main()
