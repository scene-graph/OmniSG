"""Continuous similarities and thresholded consistency, without GT matching."""
from __future__ import annotations
import math
import statistics

METRIC_NAME='SigLIP2 Image–Text Consistency Rate'


def aggregate_scores(values,aggregation='mean',threshold=None):
    if aggregation not in ['mean','max','median']:raise ValueError('invalid aggregation')
    if threshold is not None and (not math.isfinite(threshold) or not -1<=threshold<=1):
        raise ValueError('cosine threshold must be in [-1,1]')
    if any(not math.isfinite(v) or not -1.00001<=v<=1.00001 for v in values):
        raise ValueError('invalid cosine similarity')
    if not values:
        return dict(mean_similarity=None,max_similarity=None,median_similarity=None,
            min_similarity=None,std_similarity=None,aggregated_similarity=None,num_valid_views=0,evaluation_status='missing_image',threshold_used=threshold)
    mean=statistics.fmean(values);median=statistics.median(values);maximum=max(values)
    selected={'mean':mean,'max':maximum,'median':median}[aggregation]
    status='scored' if threshold is None else 'consistent' if selected>=threshold else 'inconsistent'
    return dict(mean_similarity=mean,max_similarity=maximum,median_similarity=median,
        min_similarity=min(values),std_similarity=statistics.pstdev(values),aggregated_similarity=selected,num_valid_views=len(values),evaluation_status=status,threshold_used=threshold)


def _stats(rows,threshold):
    good=[r for r in rows if r.get('aggregated_similarity') is not None and r['evaluation_status']!='error']
    values=[r['aggregated_similarity'] for r in good]
    effective=[r.get('threshold_used',threshold) for r in good]
    has_threshold=bool(good) and all(t is not None for t in effective)
    consistent=sum(v>=t for v,t in zip(values,effective)) if has_threshold else None
    return {'num_predicted':len(rows),'num_evaluated':len(good),
        'num_missing_image':sum(r['evaluation_status']=='missing_image' for r in rows),
        'num_errors':sum(r['evaluation_status']=='error' for r in rows),
        'unscored_status_counts':{status:sum(r['evaluation_status']==status for r in rows) for status in ['missing_image','invalid_crop','image_load_error','no_valid_view','error']},
        'num_consistent':consistent,'num_inconsistent':len(good)-consistent if consistent is not None else None,
        'image_coverage':len(good)/len(rows) if rows else None,
        'consistency_rate':consistent/len(good) if consistent is not None and good else None,
        'visual_semantic_consistency_rate':consistent/len(good) if consistent is not None and good else None,
        'mean_similarity':statistics.fmean(values) if values else None,
        'median_similarity':statistics.median(values) if values else None,
        'std_similarity':statistics.pstdev(values) if values else None,
        'num_unscored':len(rows)-len(good)}


def summarize(rows,scenes,threshold=None):
    reports=[]
    for scene in scenes:
        selected=[r for r in rows if r['scene_id']==scene['scene_id']]
        reports.append({'scene_id':scene['scene_id'],'modality':scene['modality'],**_stats(selected,threshold)})
    global_stats=_stats(rows,threshold)
    rates=[s['consistency_rate'] for s in reports if s['consistency_rate'] is not None]
    counts=[s['num_predicted'] for s in reports]
    by_modality={}
    for modality in sorted({s['modality'] for s in scenes}):
        selected=[r for r in rows if r['modality']==modality]
        modal_rates=[s['consistency_rate'] for s in reports if s['modality']==modality and s['consistency_rate'] is not None]
        by_modality[modality]={**_stats(selected,threshold),'macro_average_consistency_rate':statistics.fmean(modal_rates) if modal_rates else None}
    for stats in by_modality.values():
        stats['micro_average_vsc']=stats['consistency_rate']
        stats['macro_average_vsc']=stats['macro_average_consistency_rate']
    return reports,{'micro_average_vsc':global_stats['consistency_rate'],
        'macro_average_vsc':statistics.fmean(rates) if rates else None,'vsc_definition':'automatic consistency pass rate; not GT accuracy','by_modality':by_modality,'metric_name':METRIC_NAME,'threshold_used':threshold,**global_stats,
        'micro_average_consistency_rate':global_stats['consistency_rate'],
        'macro_average_consistency_rate':statistics.fmean(rates) if rates else None,
        'num_scenes':len(reports),'num_scenes_with_scores':sum(s['num_evaluated']>0 for s in reports),
        'node_count_distribution':{'min':min(counts) if counts else None,'max':max(counts) if counts else None,
            'mean':statistics.fmean(counts) if counts else None,'median':statistics.median(counts) if counts else None,
            'per_scene':{s['scene_id']:s['num_predicted'] for s in reports}}}


def scan_thresholds(rows,scenes):
    values=sorted({r['aggregated_similarity'] for r in rows if r.get('aggregated_similarity') is not None})
    # Exact decision breakpoints; no selected/recommended threshold.
    thresholds=sorted(set([-1.,1.]+values)) if values else []
    result=[]
    for threshold in thresholds:
        _,summary=summarize([dict(r,threshold_used=threshold) for r in rows],scenes,threshold)
        result.append({k:summary[k] for k in ['threshold_used','num_evaluated','num_consistent',
            'num_inconsistent','micro_average_consistency_rate','macro_average_consistency_rate','image_coverage']})
    return result
