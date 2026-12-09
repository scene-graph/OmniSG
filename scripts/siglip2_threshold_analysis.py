"""Can a SigLIP2 image-text cosine threshold separate correct from wrong predicted nodes? (VG150-50, 875 human-annotated nodes)

Input: calibration/siglip2_threshold_experiment/reports/annotations_with_siglip2.csv (human labels + siglip2_cosine).
Targets (score higher = expected better); rows whose relevant label is 'uncertain' are excluded per target.
Reports AUROC with image-cluster bootstrap CI, the in-sample best (Youden) threshold, and an image-grouped
5-fold x20 cross-validated threshold (choose on 4/5 of the images, evaluate on the held-out images).
Usage: python scripts/siglip2_threshold_analysis.py --out <dir>
"""
from __future__ import annotations

import argparse, csv, json, random
from pathlib import Path
import numpy as np

SRC = Path(__file__).resolve().parents[1] / 'outputs/paper_eval_20261107/calibration/siglip2_threshold_experiment/reports/annotations_with_siglip2.csv'


def auroc(pos, neg):
    s = np.concatenate([pos, neg]); _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    order = np.argsort(s, kind='mergesort'); r = np.empty(len(s)); r[order] = np.arange(1, len(s) + 1)
    r = (np.bincount(inv, weights=r) / cnt)[inv]
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def best_youden(x, y):
    best = None
    for t in np.unique(x):
        k = x >= t; tpr = (k & (y == 1)).sum() / max(1, (y == 1).sum()); fpr = (k & (y == 0)).sum() / max(1, (y == 0).sum())
        if best is None or tpr - fpr > best[0]:
            best = (tpr - fpr, float(t), float(tpr), float(1 - fpr), float(y[k].mean()) if k.sum() else float('nan'), float(k.mean()))
    return dict(youden=best[0], threshold=best[1], good_kept=best[2], bad_removed=best[3], kept_precision=best[4], kept_frac=best[5])


def analyse(name, desc, x, y, img):
    res = dict(target=name, definition=desc, n=int(len(y)), good=int(y.sum()), bad=int((1 - y).sum()), base_precision=float(y.mean()),
               mean_good=float(x[y == 1].mean()), mean_bad=float(x[y == 0].mean()), auroc=auroc(x[y == 1], x[y == 0]))
    rng = np.random.default_rng(42); ims = np.unique(img); idx = {i: np.where(img == i)[0] for i in ims}; b = []
    for _ in range(2000):
        s = np.concatenate([idx[i] for i in rng.choice(ims, len(ims))])
        if 0 < y[s].sum() < len(s):
            b.append(auroc(x[s][y[s] == 1], x[s][y[s] == 0]))
    res['auroc_ci95'] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    res['in_sample_best'] = best_youden(x, y)
    # mild filtering: highest threshold that still keeps >= 90% of good items (in-sample)
    ts = [t for t in np.unique(x) if ((x >= t) & (y == 1)).sum() / y.sum() >= 0.9]; t90 = max(ts); k = x >= t90
    res['keep90'] = dict(threshold=float(t90), good_kept=float((k & (y == 1)).sum() / y.sum()), bad_removed=float(((~k) & (y == 0)).sum() / (y == 0).sum()),
                         kept_precision=float(y[k].mean()))
    cv = []
    for rep in range(20):
        p = list(ims); random.Random(1000 + rep).shuffle(p)
        for f in [p[k::5] for k in range(5)]:
            te = np.isin(img, f); t = best_youden(x[~te], y[~te])['threshold']; k = x[te] >= t; yt = y[te]
            cv.append(dict(base=yt.mean(), kept_precision=yt[k].mean() if k.sum() else np.nan, kept_frac=k.mean(),
                           good_kept=(k & (yt == 1)).sum() / max(1, yt.sum()), bad_removed=((~k) & (yt == 0)).sum() / max(1, (yt == 0).sum())))
    agg = lambda k: float(np.nanmean([c[k] for c in cv]))
    res['grouped_cv'] = {k: agg(k) for k in ['base', 'kept_precision', 'kept_frac', 'good_kept', 'bad_removed']}
    res['grouped_cv']['precision_gain_pp'] = 100 * (res['grouped_cv']['kept_precision'] - res['grouped_cv']['base'])
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
    rows = list(csv.DictReader(open(SRC, encoding='utf-8-sig'))); assert len(rows) == 875
    x_all = np.array([float(r['siglip2_cosine']) for r in rows]); img_all = np.array([r['image_id'] for r in rows])
    targets = [
        ('category', 'category correct (good) vs incorrect (bad)', lambda r: {'correct': 1, 'incorrect': 0}.get(r['category_correctness'])),
        ('bbox_usable', 'box correct/partial (good) vs incorrect (bad)', lambda r: {'correct': 1, 'partial': 1, 'incorrect': 0}.get(r['refined_bbox_quality'])),
        ('bbox_tight', 'box correct (good) vs partial/incorrect (bad)', lambda r: {'correct': 1, 'partial': 0, 'incorrect': 0}.get(r['refined_bbox_quality'])),
        ('node_valid', 'exists, category correct and box correct/partial (good) vs any of them wrong (bad)',
         lambda r: None if 'uncertain' in (r['existence'], r['category_correctness'], r['refined_bbox_quality'])
         else int(r['existence'] == 'yes' and r['category_correctness'] == 'correct' and r['refined_bbox_quality'] in ('correct', 'partial'))),
    ]
    out = []
    for name, desc, f in targets:
        lab = [f(r) for r in rows]; m = np.array([v is not None for v in lab])
        out.append(analyse(name, desc, x_all[m], np.array([v for v in lab if v is not None]), img_all[m]))
    od = Path(a.out); od.mkdir(parents=True, exist_ok=True)
    (od / 'siglip2_threshold_analysis.json').write_text(json.dumps(dict(source=str(SRC), n_nodes=875, images=50, results=out), indent=1))
    for r in out:
        print(f"{r['target']:12s} n={r['n']} bad={r['bad']} AUROC={r['auroc']:.3f} CI=[{r['auroc_ci95'][0]:.3f},{r['auroc_ci95'][1]:.3f}] "
              f"in-sample t={r['in_sample_best']['threshold']:.4f} keep_good={r['in_sample_best']['good_kept']:.2f} rm_bad={r['in_sample_best']['bad_removed']:.2f} | "
              f"CV base={r['grouped_cv']['base']:.3f} kept_prec={r['grouped_cv']['kept_precision']:.3f} gain={r['grouped_cv']['precision_gain_pp']:+.1f}pp "
              f"keep_good={r['grouped_cv']['good_kept']:.2f} rm_bad={r['grouped_cv']['bad_removed']:.2f}")


if __name__ == '__main__':
    main()
