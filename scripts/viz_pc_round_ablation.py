#!/usr/bin/env python3
"""Export node graphs and visualize R1 against mainline with late-only correct nodes highlighted."""
import csv,json,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from viz_pointcloud_instances_compare import color, STRUCT
ROOT=Path('outputs/pc_ablation_r1only_20261116')
def main():
    (ROOT/'viz').mkdir(exist_ok=True)
    for d in sorted((ROOT/'r1only').iterdir()):
        if not (d/'replay_summary.json').exists():continue
        run=Path(json.loads((d/'replay_summary.json').read_text())['run_dir']); nf=run/'3d/node_first'; rn=d/'node_first'
        points=np.fromfile(run/'3d/points.bin',np.float32).reshape(-1,3)
        candidates={c['candidate_id']:c for c in json.loads((nf/'backprojected_candidates.json').read_text())['candidates']}
        ri=json.loads((rn/'final_instances.json').read_text())['instances'];mi=json.loads((nf/'final_instances.json').read_text())['instances']
        with (ROOT/'matching'/f'{d.name}_main_round_provenance.csv').open(newline='') as f: highlight={int(r['main_id'][1:]) for r in csv.DictReader(f) if r['has_r1']=='False' and r['verdict']=='correct'}
        graph=[]; rng=np.random.default_rng(0); sample=rng.choice(len(points),min(len(points),80000),replace=False); zmax=points[:,2].max()
        fig,axes=plt.subplots(1,2,figsize=(18,9));
        for ax,title,instances,npz,main in [(axes[0],'R1-only',ri,rn/'final_instances.npz',False),(axes[1],'Triple-round; magenta = correct, R2/R3 only',mi,nf/'final_instances.npz',True)]:
            bg=points[sample];bg=bg[bg[:,2]<zmax-0.35];ax.scatter(bg[:,0],bg[:,1],s=.2,c='#cccccc',lw=0)
            with np.load(npz) as arrays:
                for inst in sorted(instances,key=lambda i:-i['point_count']):
                    idx=arrays[f"instance_{inst['id']:04d}"];q=points[idx]
                    if not main:
                        if len(q): lo=q.min(0);hi=q.max(0);bbox={'center':((lo+hi)/2).tolist(),'size':(hi-lo).tolist(),'rotation':[0.0]}
                        else:bbox=None
                        graph.append({'id':f"r{inst['id']}",'label':inst['label'],'point_count':len(idx),'observations':inst['observations'],'views':sorted({candidates[o]['view'] for o in inst['observations']}),'bbox3d':bbox})
                    is_high=main and inst['id'] in highlight
                    if (inst['label'] in STRUCT and not is_high) or not len(q): continue
                    q=q[q[:,2]<zmax-.35]
                    if len(q)>4000:q=q[rng.choice(len(q),4000,replace=False)]
                    if not len(q):continue
                    ax.scatter(q[:,0],q[:,1],s=2 if is_high else .8,c=['#ff00aa' if is_high else color(inst['label'])],lw=0)
                    if is_high:
                        center=q.mean(0);ax.text(center[0],center[1],f"n{inst['id']} {inst['label']}",fontsize=7,color='#b00078',bbox=dict(fc='white',alpha=.8,ec='none'))
            ax.set_aspect('equal');ax.set_title(f'{title} ({len(instances)} nodes)');ax.set_xticks([]);ax.set_yticks([])
        fig.suptitle(d.name);fig.tight_layout();fig.savefig(ROOT/'viz'/f'{d.name}_r1only_vs_main.jpg',dpi=130);plt.close(fig)
        (d/'scene_graph_nodes.json').write_text(json.dumps({'nodes':graph},indent=2));print(d.name,flush=True)
if __name__=='__main__':main()
