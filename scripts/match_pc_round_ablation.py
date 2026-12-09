#!/usr/bin/env python3
"""Match R1 instances to mainline by candidate observation provenance."""
import collections
import csv
import json
from pathlib import Path
import numpy as np

COVERAGE_THRESHOLD = 0.5
ROOT = Path('outputs/pc_ablation_r1only_20261116')
ANNOT = Path('outputs/annotation/human_completed_20261112/pointcloud/pointcloud_human_annotations/node_first_sam3/nodes.csv')
FIELDS = 'scene r1_id r1_label r1_points r1_observations home_main_id home_label home_points coverage point_iou n_r1_pieces_of_home match_class main_verdict inherited needs_review final_verdict'.split()

def write(path, fields, rows):
    with path.open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

def classify(label, obs, home, count, coverage):
    if home is None: return 'new_dropped_in_main'
    if label != home['label']: return 'label_changed'
    if count >= 2: return 'split'
    if set(obs) == set(home['observations']): return 'identical'
    return 'subset_cov_high' if coverage >= COVERAGE_THRESHOLD else 'subset_cov_low'

def main():
    with ANNOT.open(encoding='utf-8-sig', newline='') as f:
        verdicts={(r['scene'],r['node_id']): r['verdict'] for r in csv.DictReader(f)}
    dst=ROOT/'matching'; dst.mkdir(exist_ok=True); (dst/'v1_maxiou').mkdir(exist_ok=True)
    counts=collections.Counter(); no_r1=collections.Counter()
    for d in sorted((ROOT/'r1only').iterdir()):
        if not (d/'replay_summary.json').exists(): continue
        run=Path(json.loads((d/'replay_summary.json').read_text())['run_dir']); nf=run/'3d/node_first'
        main=json.loads((nf/'final_instances.json').read_text())['instances']; r1=json.loads((d/'node_first/final_instances.json').read_text())['instances']
        candidates=json.loads((nf/'backprojected_candidates.json').read_text())['candidates']
        view={c['candidate_id']: c['view'] for c in candidates}
        rounds=json.loads((nf/'triple_round_summary.json').read_text())['rounds']; viewround={v:r['round'] for r in rounds for v in r['views']}
        by_id={m['id']:m for m in main}; owner={}
        for m in main:
            for o in m['observations']:
                if o in owner: raise ValueError(f'duplicate observation {o}')
                owner[o]=m['id']
        homes={}
        for r in r1:
            mapped={owner[o] for o in r['observations'] if o in owner}
            missing=[o for o in r['observations'] if o not in owner]
            if len(mapped)>1 or (mapped and missing): raise ValueError(f"mixed provenance {d.name} r{r['id']}: {mapped}, {missing}")
            homes[r['id']]=next(iter(mapped)) if mapped else None
        pieces=collections.Counter(h for h in homes.values() if h is not None)
        rows=[]; reverse=[]
        with np.load(nf/'final_instances.npz') as ma, np.load(d/'node_first/final_instances.npz') as ra:
            for r in r1:
                h=homes[r['id']]; m=by_id.get(h); points=set(ra[f"instance_{r['id']:04d}"].tolist())
                mp=set(ma[f'instance_{h:04d}'].tolist()) if m else set(); inter=len(points & mp)
                cov=inter/len(mp) if mp else 0; iou=inter/len(points|mp) if points|mp else 0
                cls=classify(r['label'],r['observations'],m,pieces[h],cov); inherit=cls in ('identical','subset_cov_high')
                verdict=verdicts[(d.name,f'n{h}')] if m else ''
                rows.append(dict(scene=d.name,r1_id=f"r{r['id']}",r1_label=r['label'],r1_points=len(points),r1_observations=';'.join(r['observations']),home_main_id=f'n{h}' if m else '',home_label=m['label'] if m else '',home_points=len(mp) if m else '',coverage=cov if m else '',point_iou=iou if m else '',n_r1_pieces_of_home=pieces[h] if m else 0,match_class=cls,main_verdict=verdict,inherited=inherit,needs_review=not inherit,final_verdict=verdict if inherit else ''))
                counts[cls]+=1
        for m in main:
            rs=sorted({viewround[view[o]] for o in m['observations']}); verdict=verdicts[(d.name,f"n{m['id']}")]; has=1 in rs
            reverse.append(dict(main_id=f"n{m['id']}",label=m['label'],verdict=verdict,rounds='+'.join(map(str,rs)),has_r1=has,n_r1_descendants=pieces[m['id']]))
            if not has: no_r1[verdict]+=1
        path=dst/f'{d.name}_r1_to_main.csv'; backup=dst/'v1_maxiou'/path.name
        if path.exists() and not backup.exists(): path.rename(backup)
        write(path,FIELDS,rows); write(dst/f'{d.name}_main_round_provenance.csv','main_id label verdict rounds has_r1 n_r1_descendants'.split(),reverse)
        print(d.name, len(rows), collections.Counter(r['match_class'] for r in rows), flush=True)
    print('total',dict(counts),'no_r1',dict(no_r1))
if __name__=='__main__': main()
