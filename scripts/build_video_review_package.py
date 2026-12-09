"""Build the video keyframe-object / relation human-review package (same tool as the Table 1 SAM3 text-only review).

Two stages, as for the main line:
  1. objects:   python3 scripts/build_video_review_package.py objects   --runs <run_root> --out <pkg> [--prelabel]
  2. relations: python3 scripts/build_video_review_package.py relations --runs <run_root> --out <pkg> \
                    --keyframe-review <pkg>/annotations/omnisg_sam3_keyframe_review.json [--prelabel]
     (only edges whose two endpoint tracks were judged valid are reviewed; the rest can never be valid)
Check that the builder reproduces the main-line data files:
                python3 scripts/build_video_review_package.py verify

<run_root> holds <video_id>/<video_id>/{scene_graph.json, video/, visualizations/video_bbox.mp4}.
--prelabel adds hints transferred from the main-line HUMAN review (outputs/annotation/human_completed_20261112):
an SD0 track inherits the main verdict when it overlaps a main track with mean keyframe mask IoU >= 0.5 and the same
label; a relation inherits when both endpoints are matched, the predicate is identical and the time ranges overlap.
Hints are shown in the tool only; the exported `verdict` is always what the reviewer clicks.
"""
import argparse, collections, csv, glob, json, os, shutil, sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from omnisg.vision import rle as rle_codec  # noqa: E402

MAIN_RUNS = REPO / 'outputs/paper_eval_20261107/video/sam3_textonly/runs'
MAIN_PKG = REPO / 'outputs/annotation/human_completed_20261112/video/video_review_sam3_textonly'
SELECTION = REPO / 'data/splits/pvsg_video_eval_set_20261111.csv'
TOOL_FILES = ['keyframe_review.html', 'keyframe_review.js', 'relation_review.html', 'relation_review.js', 'mask_rle.js']


def load_js(path):
    s = Path(path).read_text()
    return json.loads(s[s.index('=') + 1:].strip().rstrip(';'))


def videos_in(runs):
    return sorted(v for v in os.listdir(runs) if glob.glob(str(Path(runs) / v / '*' / 'scene_graph.json')))


def scene_graph(runs, v):
    return json.load(open(glob.glob(str(Path(runs) / v / '*' / 'scene_graph.json'))[0]))


def keyframes(runs, v):
    d = Path(glob.glob(str(Path(runs) / v / '*' / ''))[0])
    return [(f['kf']['frame'], f['kf']['time']) for f in json.load(open(d / 'video' / 'frame_graphs.json'))]


def track_samples(node):
    return {round(float(t['time']), 3): t['mask_rle'] for t in node['grounding']['track'] if t.get('mask_rle')}


def build_video(runs, v):
    sg = scene_graph(runs, v)
    kfs = keyframes(runs, v)
    samples = {n['id']: track_samples(n) for n in sg['nodes']}
    nodes = [{'id': n['id'], 'track_id': n['track_id'], 'label': n['label'],
              'display': 'T' + str(int(n['track_id'].split('_')[-1]))} for n in sg['nodes']]
    frames = [{'frame': fr, 'time': t, 'nodes': [n['id'] for n in sg['nodes'] if round(t, 3) in samples[n['id']]]}
              for fr, t in kfs]
    intervals = {nid: [min(s), max(s)] for nid, s in samples.items() if s}
    times = sorted({round(float(t['time']), 3) for n in sg['nodes'] for t in n['grounding']['track']})
    return sg, {'id': v, 'nodes': nodes}, {'frames': frames, 'intervals': intervals}, \
        {'times': times, 'tracks': {nid: {str(t): r for t, r in sorted(s.items())} for nid, s in samples.items()}}


def relation_clip(sg, v, valid=None):
    edges = [{'id': e['id'], 'subject': e['subject'], 'predicate': e['predicate'], 'object': e['object'],
              'confidence': e.get('confidence'), 'time_range': e['time_range']} for e in sg['edges']
             if valid is None or ((v, e['subject']) in valid and (v, e['object']) in valid)]
    return {'id': v, 'nodes': {n['id']: {'label': n['label'], 'track_id': n['track_id']} for n in sg['nodes']},
            'edges': edges}


def valid_tracks(review_path):
    tr = collections.defaultdict(list)
    for r in json.load(open(review_path)):
        tr[(r['video_id'], r['node_id'])].append(r['verdict'] == 'correct')
    return {k for k, v in tr.items() if all(v)}


def write_js(path, var, obj):
    Path(path).write_text(f'const {var} = ' + json.dumps(obj, ensure_ascii=False) + ';\n')


# ---------------- pre-labels from the main-line human review ----------------
def mask_iou(a, b):
    ma, mb = rle_codec.decode_mask(a).astype(bool), rle_codec.decode_mask(b).astype(bool)
    u = np.logical_or(ma, mb).sum()
    return float(np.logical_and(ma, mb).sum() / u) if u else 0.0


def match_tracks(runs, v):
    """SD0 node id -> (main node id, mean keyframe IoU, same_label) for the best-overlapping main track."""
    sg_s, sg_m = scene_graph(runs, v), scene_graph(MAIN_RUNS, v)
    kts = [round(t, 3) for _, t in keyframes(runs, v)]
    assert kts == [round(t, 3) for _, t in keyframes(MAIN_RUNS, v)], (v, 'keyframes differ from main line')
    ms = {n['id']: track_samples(n) for n in sg_m['nodes']}
    labels_m = {n['id']: n['label'] for n in sg_m['nodes']}
    out = {}
    for n in sg_s['nodes']:
        ss = track_samples(n)
        best = (None, 0.0)
        for mid, msamp in ms.items():
            shared = [t for t in kts if t in ss or t in msamp]
            if not shared:
                continue
            ious = [mask_iou(ss[t], msamp[t]) if t in ss and t in msamp else 0.0 for t in shared]
            score = sum(ious) / len(ious)
            if score > best[1]:
                best = (mid, score)
        out[n['id']] = (best[0], round(best[1], 3), best[0] is not None and labels_m[best[0]] == n['label'])
    return out


def main_verdicts():
    ann = MAIN_PKG / 'annotations'
    valid = valid_tracks(ann / 'omnisg_sam3_keyframe_review.json')
    reviewed = {(r['video_id'], r['node_id']) for r in json.load(open(ann / 'omnisg_sam3_keyframe_review.json'))}
    rel = {(r['video_id'], r['edge_id']): r['verdict'] for r in json.load(open(ann / 'omnisg_sam3_relation_review.json'))}
    return valid, reviewed, rel


def object_prelabels(runs, vids):
    valid, reviewed, _ = main_verdicts()
    pre, rows = {}, []
    for v in vids:
        for sid, (mid, iou, same) in match_tracks(runs, v).items():
            inherit = iou >= 0.5 and same and (v, mid) in reviewed
            verdict = ('correct' if (v, mid) in valid else 'incorrect') if inherit else None
            pre.setdefault(v, {})[sid] = {'main_node': mid, 'iou': iou, 'same_label': same, 'verdict': verdict}
            rows.append(dict(video_id=v, node_id=sid, main_node=mid, mean_keyframe_iou=iou, same_label=same,
                             prelabel_source='main_match' if inherit else 'none', prelabel_verdict=verdict))
    return pre, rows


def relation_prelabels(runs, clips):
    _, _, rel = main_verdicts()
    pre, rows = {}, []
    for clip in clips:
        v = clip['id']
        match = {s: m for s, (m, iou, same) in match_tracks(runs, v).items() if iou >= 0.5 and same}
        main_edges = scene_graph(MAIN_RUNS, v)['edges']
        for e in clip['edges']:
            hit = None
            if e['subject'] in match and e['object'] in match:
                for me in main_edges:
                    if (me['subject'], me['object'], me['predicate']) == (match[e['subject']], match[e['object']], e['predicate']) \
                            and me['time_range'][0] <= e['time_range'][1] and e['time_range'][0] <= me['time_range'][1]:
                        hit = me
                        break
            verdict = rel.get((v, hit['id'])) if hit else None
            if hit and verdict is None:   # main edge not reviewed => an endpoint was invalid in the main line
                verdict = 'incorrect'
            pre.setdefault(v, {})[e['id']] = {'main_edge': hit['id'] if hit else None, 'verdict': verdict}
            rows.append(dict(video_id=v, edge_id=e['id'], main_edge=hit['id'] if hit else None,
                             prelabel_source='main_match' if hit else 'none', prelabel_verdict=verdict))
    return pre, rows


def write_csv(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ---------------- tool patches (copies only; the original package is never touched) ----------------
KF_HINT_JS = r'''
// ---- SD0 package additions: storage key + main-line pre-label hints (verdict is still clicked by the reviewer) ----
const sd0Hint = (videoId, id) => (typeof objectPrelabels !== "undefined" ? objectPrelabels[videoId]?.[id] : undefined);
const sd0HintText = (hint) => !hint?.main_node ? "主线参考：无匹配，需从头判断"
  : hint.verdict ? "主线参考：" + (hint.verdict === "correct" ? "正确" : "错误") + "（匹配主线 " + hint.main_node + "，IoU " + hint.iou + "）"
  : "主线参考：无（最接近主线 " + hint.main_node + "，IoU " + hint.iou + (hint.same_label ? "" : "，类别不同") + "）";
new MutationObserver(() => {
  if (!nodeId) return;
  const el = get("interval");
  const text = sd0HintText(sd0Hint(video().id, nodeId));
  if (!el.textContent.includes("主线参考")) el.textContent += " · " + text;
}).observe(get("label"), { childList: true, characterData: true, subtree: true });
new MutationObserver(() => {
  for (const label of targets.querySelectorAll("label.choice")) {
    if (label.dataset.sd0) continue;
    label.dataset.sd0 = "1";
    const name = label.querySelector("span");
    const node = video().nodes.find((n) => n.display + " · " + n.label === name.textContent);
    const hint = node && sd0Hint(video().id, node.id);
    name.textContent += hint?.verdict ? (hint.verdict === "correct" ? "  [主线:正确]" : "  [主线:错误]") : "  [待标]";
  }
}).observe(targets, { childList: true });
'''

REL_HINT_JS = r'''
// ---- SD0 package additions: main-line pre-label hints (verdict is still clicked by the reviewer) ----
new MutationObserver(() => {
  const relation = edge();
  if (!relation) return;
  const hint = typeof relationPrelabels !== "undefined" ? relationPrelabels[clip().id]?.[relation.id] : undefined;
  const el = get("range");
  if (el.textContent.includes("主线参考")) return;
  el.textContent += hint?.verdict ? " · 主线参考：" + (hint.verdict === "correct" ? "正确" : "错误") + "（主线 " + hint.main_edge + "）"
    : " · 主线参考：无匹配，需从头判断";
}).observe(get("relation"), { childList: true, subtree: true });
'''


def install_tool(out, tag):
    for f in TOOL_FILES:
        shutil.copy2(MAIN_PKG / f, out / f)
    kj = (out / 'keyframe_review.js').read_text()
    kj = kj.replace('"omnisg-sam3-textonly-keyframe-review-v1"', f'"omnisg-{tag}-keyframe-review-v1"')
    (out / 'keyframe_review.js').write_text(kj + KF_HINT_JS)
    rj = (out / 'relation_review.js').read_text()
    rj = rj.replace('"omnisg-sam3-textonly-relation-review-v1"', f'"omnisg-{tag}-relation-review-v1"')
    start, end = rj.index('const initialReview = {'), rj.index('for (const [videoId, reviews] of Object.entries(keyframeJudgments))')
    rj = rj[:start] + 'const initialReview = {};\nconst keyframeJudgments = {};\n' + rj[end:]
    (out / 'relation_review.js').write_text(rj + REL_HINT_JS)
    for html, script in (('keyframe_review.html', 'keyframe_review.js'), ('relation_review.html', 'relation_review.js')):
        h = (out / html).read_text()
        pre = 'prelabels_objects.js' if html.startswith('keyframe') else 'prelabels_relations.js'
        h = h.replace(f'<script src="{script}', f'<script src="{pre}"></script>\n<script src="{script}')
        h = h.replace('<title>OmniSG', f'<title>OmniSG [{tag}]').replace('<h1>OmniSG', f'<h1>OmniSG [{tag}]')
        (out / html).write_text(h)
    for name, var in (('prelabels_objects.js', 'objectPrelabels'), ('prelabels_relations.js', 'relationPrelabels')):
        if not (out / name).exists():
            write_js(out / name, var, {})


def copy_media(runs, v, out, kfs, masks):
    md = out / 'media' / v
    (md / 'keyframes').mkdir(parents=True, exist_ok=True)
    sel = {r['video_id']: r for r in csv.DictReader(open(SELECTION))}[v]
    shutil.copy2(sel['video_path'], md / 'original.mp4')
    shutil.copy2(glob.glob(str(Path(runs) / v / '*' / 'visualizations' / 'video_bbox.mp4'))[0], md / 'video_bbox.mp4')
    frames = sorted(glob.glob(os.path.join(sel['frame_path'], '*')))
    for fr, _ in kfs:
        Image.open(frames[fr]).convert('RGB').save(md / 'keyframes' / f'{fr}.jpg', quality=92)
    (md / 'track_masks.js').write_text(f'maskData.set({json.dumps(v)},' + json.dumps(masks) + ');\n')


def cmd_objects(a):
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'annotations').mkdir(exist_ok=True)
    vids = videos_in(runs)
    data, kdata = [], {}
    for v in vids:
        sg, vd, kd, masks = build_video(runs, v)
        data.append(vd); kdata[v] = kd
        copy_media(runs, v, out, keyframes(runs, v), masks)
    write_js(out / 'data.js', 'videos', data)
    write_js(out / 'keyframes_data.js', 'keyframeData', kdata)
    if a.prelabel:
        pre, rows = object_prelabels(runs, vids)
        write_js(out / 'prelabels_objects.js', 'objectPrelabels', pre)
        write_csv(out / 'annotations' / 'prelabels_objects.csv', rows)
        n = len(rows); k = sum(r['prelabel_source'] == 'main_match' for r in rows)
        print(f'object pre-labels: {k}/{n} tracks inherit a main-line verdict, {n - k} to label from scratch')
    install_tool(out, a.tag)
    print(f'{sum(len(d["nodes"]) for d in data)} tracks in {len(vids)} videos -> {out}/keyframe_review.html')


def cmd_relations(a):
    runs, out = Path(a.runs), Path(a.out)
    valid = valid_tracks(a.keyframe_review) if a.keyframe_review else None   # None = all edges
    clips = [relation_clip(scene_graph(runs, v), v, valid) for v in videos_in(runs)]
    write_js(out / 'relation_data.js', 'relationClips', clips)
    if a.prelabel:
        pre, rows = relation_prelabels(runs, clips)
        write_js(out / 'prelabels_relations.js', 'relationPrelabels', pre)
        if rows:
            write_csv(out / 'annotations' / 'prelabels_relations.csv', rows)
        k = sum(r['prelabel_source'] == 'main_match' for r in rows)
        print(f'relation pre-labels: {k}/{len(rows)} inherit a main-line verdict')
    print(f'{sum(len(c["edges"]) for c in clips)} relations ({"two valid endpoints" if valid else "all edges"}) -> {out}/relation_review.html')


def cmd_verify(_):
    """Rebuild the main-line data files from the main runs and compare with the files used for Table 1."""
    data, kdata, rel = load_js(MAIN_PKG / 'data.js'), load_js(MAIN_PKG / 'keyframes_data.js'), load_js(MAIN_PKG / 'relation_data.js')
    valid = valid_tracks(MAIN_PKG / 'annotations' / 'omnisg_sam3_keyframe_review.json')
    ok = True
    for ref in data:
        v = ref['id']
        sg, vd, kd, masks = build_video(MAIN_RUNS, v)
        ref_masks = load_js_masks(MAIN_PKG / 'media' / v / 'track_masks.js')
        ref_rel = next(c for c in rel if c['id'] == v)
        checks = {'data.js': vd == ref, 'keyframes_data.js': kd == kdata[v],
                  'relation_data.js': relation_clip(sg, v, valid) == ref_rel,
                  'track_masks.js': masks == ref_masks}
        ok &= all(checks.values())
        print(v, ' '.join(f'{k}={"OK" if c else "DIFF"}' for k, c in checks.items()))
    print('ALL IDENTICAL' if ok else 'DIFFERENCES FOUND')
    return 0 if ok else 1


def load_js_masks(path):
    s = Path(path).read_text()
    return json.loads(s[s.index(',') + 1:s.rindex(')')])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('objects', 'relations'):
        s = sub.add_parser(name)
        s.add_argument('--runs', required=True)
        s.add_argument('--out', required=True)
        s.add_argument('--tag', default='sd0')
        s.add_argument('--prelabel', action='store_true')
        if name == 'relations':
            s.add_argument('--keyframe-review', help='omit to include ALL edges (review relations before objects)')
    sub.add_parser('verify')
    a = p.parse_args()
    sys.exit({'objects': cmd_objects, 'relations': cmd_relations, 'verify': cmd_verify}[a.cmd](a) or 0)
