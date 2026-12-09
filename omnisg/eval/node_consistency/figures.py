"""Offline descriptive figures; no GT, calibration or model selection."""
from pathlib import Path
import numpy as np


def generate_figures(output,rows,scene_rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=Path(output)/'figures';folder.mkdir(exist_ok=True)
    modalities=['image','video','pointcloud'];names=['Image','Video','3D']
    groups=[[r['aggregated_similarity'] for r in rows if r['modality']==m and r.get('aggregated_similarity') is not None] for m in modalities]
    def save(fig,name):
        fig.tight_layout();fig.savefig(folder/name,dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    for ax,values,name in zip(axes,groups,names):
        ax.hist(values,bins=15);ax.set(title=name,xlabel='Cosine similarity',ylabel='Nodes')
    save(fig,'similarity_distributions.png')
    fig,ax=plt.subplots(figsize=(6,4))
    nonempty=[(name,values) for name,values in zip(names,groups) if values]
    if nonempty:ax.boxplot([v for _,v in nonempty],tick_labels=[n for n,_ in nonempty])
    ax.set(ylabel='Cosine similarity');save(fig,'modality_comparison.png')
    fig,ax=plt.subplots(figsize=(6,4))
    thresholds=np.linspace(-1,1,401)
    scans=[]
    for m,name,values in zip(modalities,names,groups):
        if values:
            rates=[float(np.mean(np.asarray(values)>=t)) for t in thresholds]
            ax.plot(thresholds,rates,label=name)
            scans.extend({'modality':m,'threshold':float(t),'automatic_pass_rate':v} for t,v in zip(thresholds,rates))
    ax.set(xlabel='Cosine threshold',ylabel='Automatic consistency pass rate',ylim=(0,1))
    if ax.lines:ax.legend()
    save(fig,'threshold_sensitivity.png')
    fig,ax=plt.subplots(figsize=(max(6,len(scene_rows)*1.5),4))
    good=[r for r in scene_rows if r['mean_similarity'] is not None]
    ax.bar([r['scene_id'] for r in good],[r['mean_similarity'] for r in good]);ax.tick_params(axis='x',rotation=25)
    ax.set(ylabel='Mean node cosine similarity');save(fig,'scene_mean_similarity.png')
    fig,ax=plt.subplots(figsize=(7,4))
    for m,name in zip(modalities,names):
        selected=[r for r in rows if r['modality']==m and r.get('num_valid_views',0)>1]
        if selected:ax.plot(['Mean','Median','Max'],[np.mean([r[k] for r in selected]) for k in ['mean_similarity','median_similarity','max_similarity']],marker='o',label=name)
    ax.set(ylabel='Average node similarity (multiview nodes)')
    if ax.lines:ax.legend()
    save(fig,'multiview_comparison.png')
    return scans
