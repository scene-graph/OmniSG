"""RelCLIPScore (NegCLIP ViT-B/32, paper Eq.1 union-crop cosine) on the 1273 node-first VG150-50 predicted triples,
then test whether any score threshold separates human-valid (Y) from invalid (N) triples.

Phases (run in order):
  prepare  CPU  crops + manifest from predicted_relations.json (labels NOT read)
  score    GPU  cosine per triple (same model, weights, preprocessing and text format as
                outputs/relclipscore_image; re-scores 3 of its crops as a consistency check)
  analyze  CPU  joins the human triple verdicts; AUROC, threshold scan, image-grouped cross-validated threshold
Usage: python scripts/relclip_vg150_threshold.py <phase> --root outputs/relclipscore_vg150_50_20261110
"""
from __future__ import annotations

import argparse, csv, hashlib, json, math, os, random, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
PRED = REPO / 'outputs/paper_eval_20261107/image/node_first_50/human_annotation_relations/predicted_relations.json'
PRED_SHA = '2151b5e2cef05a9b33f417847e224c35aec07384efddf0682642f9170f2c7c47'
IMAGES = REPO / 'outputs/annotation/vg150_50/vg150_50_relation_annotation/images'
LABELS = REPO / 'outputs/paper_eval_20261107/image/node_first_50/human_annotation_relations/annotations_completed_20261110/final_triple_annotations.csv'
OLD = Path(os.environ.get('RELCLIP_OLD_DIR', 'outputs/relclipscore_image'))


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def save(p, d):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, ensure_ascii=False, indent=1, allow_nan=False))


def write_csv(p, rows):
    with open(p, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def prepare(root):
    if (root / 'manifest.json').exists():
        raise SystemExit('already prepared')
    assert sha(PRED) == PRED_SHA, 'predicted_relations.json changed'
    pred = json.load(open(PRED)); rows = []
    (root / 'crops').mkdir(parents=True, exist_ok=True)
    for im in pred['images']:
        if not im.get('relations'):
            continue
        img = Image.open(IMAGES / f"{im['image_id']}.png").convert('RGB'); W, H = img.size
        for r in im['relations']:
            s, o = r['subject']['bbox_xyxy'], r['object']['bbox_xyxy']
            row = dict(annotation_key=r['annotation_key'], image_id=im['image_id'], edge_id=r['edge_id'],
                       subject=r['subject']['label'], predicate=r['predicate'], object=r['object']['label'],
                       text=f"{r['subject']['label']} {r['predicate']} {r['object']['label']}", status='ok', error='')
            try:
                if not s or not o:
                    raise ValueError('missing_bbox')
                u = [min(s[0], o[0]), min(s[1], o[1]), max(s[2], o[2]), max(s[3], o[3])]
                c = [max(0, u[0]), max(0, u[1]), min(W, u[2]), min(H, u[3])]
                if c[2] <= c[0] or c[3] <= c[1]:
                    raise ValueError('union_outside_image')
                crop = [math.floor(c[0]), math.floor(c[1]), math.ceil(c[2]), math.ceil(c[3])]
                uid = r['annotation_key'].replace('/', '__')
                cp = root / 'crops' / f'{uid}.png'; img.crop(crop).save(cp)
                ua = (crop[2] - crop[0]) * (crop[3] - crop[1])
                row.update(uid=uid, crop_xyxy=json.dumps(crop), crop_path=str(cp), crop_sha256=sha(cp),
                           union_area_frac_of_image=round(ua / (W * H), 4))
            except ValueError as e:
                row.update(uid='', crop_xyxy='', crop_path='', crop_sha256='', union_area_frac_of_image='', status='invalid', error=str(e))
            rows.append(row)
    save(root / 'manifest.json', rows); write_csv(root / 'manifest.csv', rows)
    save(root / 'config.json', dict(
        model='Nano1337/negclip (NegCLIP ViT-B/32), same snapshot/weights as ' + str(OLD),
        text='subject_label + " " + predicate + " " + object_label (no template)',
        crop='paper exact union of the two predicted boxes, clipped to image, floor/ceil, no padding, real background',
        score='raw cosine of L2-normalised image/text embeddings (paper Eq.1 before max(.,0))',
        predictions=str(PRED), predictions_sha256=PRED_SHA, images=str(IMAGES), labels_read_in_prepare=False,
        manifest_sha256=sha(root / 'manifest.json')))
    print('PREPARED', Counter(r['status'] for r in rows))


def score(root):
    import torch, open_clip
    cfg = json.load(open(root / 'config.json')); assert sha(root / 'manifest.json') == cfg['manifest_sha256']
    paths = json.load(open(OLD / 'environment/model_paths.json')); mdir = str(Path(paths['open_clip_model.safetensors']).parent)
    old_cfg = json.load(open(OLD / 'config.json')); assert sha(Path(mdir) / 'open_clip_model.safetensors') == old_cfg['model_weight_sha256']
    torch.manual_seed(42); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    model, preprocess = open_clip.create_model_from_pretrained('local-dir:' + mdir, device='cuda', precision='fp32'); model.eval()
    tok = open_clip.get_tokenizer('local-dir:' + mdir)
    rows = [r for r in json.load(open(root / 'manifest.json')) if r['status'] == 'ok']

    def enc_img(paths_):
        out = []
        for i in range(0, len(paths_), 32):
            x = torch.stack([preprocess(Image.open(p).convert('RGB')) for p in paths_[i:i + 32]]).cuda()
            with torch.inference_mode():
                out.append(torch.nn.functional.normalize(model.encode_image(x).float(), dim=-1).cpu())
        return torch.cat(out)

    def enc_txt(texts):
        out = []
        for i in range(0, len(texts), 64):
            with torch.inference_mode():
                out.append(torch.nn.functional.normalize(model.encode_text(tok(texts[i:i + 64]).cuda()).float(), dim=-1).cpu())
        return torch.cat(out)

    I = enc_img([r['crop_path'] for r in rows]); T = enc_txt([r['text'] for r in rows])
    cos = (I * T).sum(-1).tolist()
    scores = {r['annotation_key']: c for r, c in zip(rows, cos)}
    assert all(math.isfinite(c) and -1 <= c <= 1 for c in cos)
    # consistency with the earlier RelCLIPScore experiment (same model, its own crops/texts)
    old = [r for r in json.load(open(OLD / 'scores/relation_scores.json')) if r.get('evaluation_status') == 'scored'][:5]
    oi = enc_img([r['crop_path'] for r in old]); ot = enc_txt([r['input_text'] for r in old])
    diffs = [abs(float(a) - r['raw_cosine_similarity']) for a, r in zip((oi * ot).sum(-1), old)]
    assert max(diffs) < 1e-4, diffs
    save(root / 'scores.json', dict(scores=scores, n=len(scores), consistency_vs_previous_experiment=dict(rows=len(old), max_abs_diff=max(diffs)),
                                    gpu=torch.cuda.get_device_name(), versions=dict(torch=torch.__version__, open_clip=open_clip.__version__)))
    print('SCORED', len(scores), 'consistency max diff', max(diffs))


def auroc(pos, neg):
    s = np.concatenate([pos, neg]); r = np.argsort(np.argsort(s, kind='mergesort'), kind='mergesort').astype(float) + 1
    # average ranks for ties
    vals, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r); r = (sums / cnt)[inv]
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def scan(x, y):
    """All thresholds: keep triples with score >= t."""
    out = []
    P, N = int(y.sum()), int((1 - y).sum())
    for t in np.unique(x):
        keep = x >= t; tp = int((y[keep] == 1).sum()); fp = int(keep.sum() - tp)
        tpr, fpr = tp / P, fp / N
        out.append(dict(threshold=float(t), kept=int(keep.sum()), kept_frac=float(keep.mean()), kept_precision=tp / max(1, keep.sum()),
                        valid_retained=tpr, invalid_removed=1 - fpr, youden=tpr - fpr))
    return out


def analyze(root):
    sc = json.load(open(root / 'scores.json'))['scores']
    lab = {r['annotation_key']: r for r in csv.DictReader(open(LABELS, encoding='utf-8-sig'))}
    man = {r['annotation_key']: r for r in json.load(open(root / 'manifest.json'))}
    assert set(lab) == set(man), 'label / prediction keys differ'
    keys = [k for k in lab if k in sc]
    x = np.array([sc[k] for k in keys]); y = np.array([1 if lab[k]['verdict'] == 'Y' else 0 for k in keys])
    img = np.array([lab[k]['image_id'] for k in keys])
    res = dict(n=len(keys), n_unscored=len(lab) - len(keys), valid=int(y.sum()), invalid=int((1 - y).sum()), base_precision=float(y.mean()))
    res['score_stats'] = {name: dict(mean=float(v.mean()), median=float(np.median(v)), std=float(v.std()), p10=float(np.percentile(v, 10)), p90=float(np.percentile(v, 90)))
                          for name, v in [('valid_Y', x[y == 1]), ('invalid_N', x[y == 0])]}
    res['auroc_raw'] = auroc(x[y == 1], x[y == 0])
    # image-cluster bootstrap CI
    rng = np.random.default_rng(42); ims = np.unique(img); idx = {i: np.where(img == i)[0] for i in ims}; boots = []
    for _ in range(2000):
        sel = np.concatenate([idx[i] for i in rng.choice(ims, len(ims))])
        yy, xx = y[sel], x[sel]
        if 0 < yy.sum() < len(yy):
            boots.append(auroc(xx[yy == 1], xx[yy == 0]))
    res['auroc_raw_ci95_image_bootstrap'] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    # within-image z-score (removes image-level offsets)
    z = x.copy()
    for i in ims:
        m = img == i; sd = x[m].std(); z[m] = (x[m] - x[m].mean()) / (sd if sd > 0 else 1)
    res['auroc_within_image_z'] = auroc(z[y == 1], z[y == 0])
    # in-sample threshold table (optimistic) + operating points
    tab = scan(x, y); best = max(tab, key=lambda r: r['youden'])
    res['in_sample_best_youden'] = best
    ops = []
    for target in [0.95, 0.90, 0.80]:
        cand = [r for r in tab if r['valid_retained'] >= target]
        r = max(cand, key=lambda r: r['threshold']); ops.append(dict(keep_at_least_valid=target, **r))
    res['in_sample_operating_points'] = ops
    # image-grouped 5-fold CV, repeated 20x: pick threshold on train (max Youden), evaluate on held-out images
    cv = []
    for rep in range(20):
        perm = list(ims); random.Random(1000 + rep).shuffle(perm); folds = [perm[k::5] for k in range(5)]
        for f in folds:
            te = np.isin(img, f); tr = ~te
            t = max(scan(x[tr], y[tr]), key=lambda r: r['youden'])['threshold']
            keep = x[te] >= t; yt = y[te]
            tp = int((yt[keep] == 1).sum()); P = int(yt.sum()); N = int(len(yt) - P)
            cv.append(dict(rep=rep, threshold=t, test_n=int(len(yt)), test_base_precision=float(yt.mean()),
                           kept_frac=float(keep.mean()), kept_precision=float(tp / keep.sum()) if keep.sum() else float('nan'),
                           valid_retained=tp / P if P else float('nan'), invalid_removed=float(((~keep) & (yt == 0)).sum() / N) if N else float('nan')))
    def m(k):
        v = np.array([c[k] for c in cv], float); v = v[np.isfinite(v)]; return dict(mean=float(v.mean()), p5=float(np.percentile(v, 5)), p95=float(np.percentile(v, 95)))
    res['grouped_cv_5fold_x20'] = {k: m(k) for k in ['threshold', 'test_base_precision', 'kept_precision', 'kept_frac', 'valid_retained', 'invalid_removed']}
    res['grouped_cv_precision_gain'] = m.__call__('kept_precision')['mean'] - m('test_base_precision')['mean']
    # per predicate (>=5 Y and >=5 N)
    pp = defaultdict(list)
    for k, xi, yi in zip(keys, x, y):
        pp[man[k]['predicate']].append((xi, yi))
    per = []
    for p, v in pp.items():
        a = np.array(v); Y = a[a[:, 1] == 1, 0]; Nn = a[a[:, 1] == 0, 0]
        row = dict(predicate=p, n=len(a), valid=len(Y), invalid=len(Nn), valid_rate=round(len(Y) / len(a), 3), mean_score=round(float(a[:, 0].mean()), 4))
        row['auroc'] = round(auroc(Y, Nn), 3) if len(Y) >= 5 and len(Nn) >= 5 else ''
        per.append(row)
    per.sort(key=lambda r: -r['n']); write_csv(root / 'per_predicate.csv', per)
    res['predicates_with_auroc'] = [r for r in per if r['auroc'] != '']
    write_csv(root / 'threshold_scan.csv', tab); write_csv(root / 'grouped_cv_folds.csv', cv)
    write_csv(root / 'triple_scores_with_labels.csv', [dict(annotation_key=k, image_id=lab[k]['image_id'], text=man[k]['text'], verdict=lab[k]['verdict'],
                                                            raw_cosine=round(float(sc[k]), 6), within_image_z=round(float(zz), 4)) for k, zz in zip(keys, z)])
    save(root / 'analysis.json', res)
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        bins = np.linspace(x.min(), x.max(), 40)
        ax[0].hist(x[y == 1], bins, alpha=.6, label=f'valid (Y) n={int(y.sum())}', color='#16a34a')
        ax[0].hist(x[y == 0], bins, alpha=.6, label=f'invalid (N) n={int((1 - y).sum())}', color='#dc2626')
        ax[0].axvline(best['threshold'], ls='--', c='k', lw=1); ax[0].set_xlabel('RelCLIPScore raw cosine (NegCLIP B/32)'); ax[0].set_ylabel('triples'); ax[0].legend()
        fpr = [1 - r['invalid_removed'] for r in tab]; tpr = [r['valid_retained'] for r in tab]
        ax[1].plot(fpr, tpr, c='#2563eb'); ax[1].plot([0, 1], [0, 1], ls=':', c='grey')
        ax[1].set_xlabel('invalid kept (FPR)'); ax[1].set_ylabel('valid kept (TPR)'); ax[1].set_title(f"AUROC {res['auroc_raw']:.3f}")
        fig.tight_layout(); fig.savefig(root / 'relclip_threshold.png', dpi=140)
    except ImportError:
        pass
    print(json.dumps({k: res[k] for k in ['n', 'valid', 'invalid', 'base_precision', 'auroc_raw', 'auroc_raw_ci95_image_bootstrap', 'auroc_within_image_z',
                                          'in_sample_best_youden', 'grouped_cv_5fold_x20', 'grouped_cv_precision_gain']}, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('phase', choices=['prepare', 'score', 'analyze']); ap.add_argument('--root', required=True)
    a = ap.parse_args(); root = Path(a.root); root.mkdir(parents=True, exist_ok=True)
    globals()[a.phase](root)
