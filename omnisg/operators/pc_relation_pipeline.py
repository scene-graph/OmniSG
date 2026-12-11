"""Physical proposals -> pair views -> six-pair VLM batches -> geometry fallback."""
from __future__ import annotations
import json
import math
from pathlib import Path
from PIL import Image, ImageDraw
from ..vision.pc_pair_scoring import score_instance_pairs, select_instance_pairs
from .image_relation_batch import predict_batch


def _save(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp'); temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8'); temp.replace(path)


def predict_pointcloud_relations(ctx):
    from .pc_graph import _stats, _pair_crop, geometric_pair_fallback
    from ..llm import resolve_model
    cfg=ctx.config.get('pointcloud') or {}
    settings=cfg.get('relationship_prediction') or {}
    threshold=float(settings.get('score_threshold',.5)); capacity=int(settings.get('pairs_per_batch',6))
    if not math.isfinite(threshold) or not 0<=threshold<=1 or capacity<1:
        raise ValueError('invalid relationship proposal threshold or batch capacity')
    nodes=ctx.state['instances']; data=ctx.state['pc']; root=Path(ctx.state['pc_dir'])/'relation_prediction'
    root.mkdir(parents=True,exist_ok=True)
    scores=score_instance_pairs(data['points'],nodes,cfg.get('physical_pair_scoring'))
    # Threshold, optionally followed by the per-node top-K union (same helper as the
    # Relate Anything path). Without top_k_per_node this equals score >= threshold.
    select_instance_pairs(scores,threshold,settings.get('top_k_per_node'))
    _save(root/'physical_pair_scores.json',scores)
    ctx.state['pc_physical_pairs']=scores
    ctx.state['inst_stats']=_stats(data,nodes)
    node_map={f'n{i}':{'id':f'n{i}','label':n.get('label') or n.get('hint') or 'object'} for i,n in enumerate(nodes)}
    views=[]; failed=[]
    selected=[(r,int(r['node_a'][1:]),int(r['node_b'][1:])) for r in scores['pairs'] if r['selected']]
    view_cfg=cfg.get('relationship_view_selection') or {}
    # Pair views are independent, so render them concurrently (results keep the pair order).
    # relationship_view_selection.workers: 1 = one pair at a time.
    workers=max(1,min(int(view_cfg.get('workers',8)),len(selected) or 1))
    if workers>1 and view_cfg.get('method','original')=='visibility_aware':
        from ..vision.relationship_views import prepare_relationship_views
        from concurrent.futures import ThreadPoolExecutor
        prepare_relationship_views(ctx)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            paths=list(pool.map(lambda job:_pair_crop(ctx,job[1],job[2]),selected))
    else:
        paths=[_pair_crop(ctx,a,b) for _,a,b in selected]
    for (r,a,b),path in zip(selected,paths):
        if path:
            views.append({'task_id':r['pair_id'],'node_a':r['node_a'],'node_b':r['node_b'],'image':path})
        else: failed.append((a,b))
    _save(root/'pair_views.json',{'views':views,'no_valid_view_pairs':failed})
    fallback=geometric_pair_fallback(ctx,failed)
    _save(root/'geometric_fallback.json',fallback)
    edges=list(fallback['edges']); results=[]; batches=[]; calls=0
    entry=resolve_model((cfg.get('relationship_prediction') or {}).get('model') or ctx.model,
                        ctx.config.get('registry')) if views else None
    # Use existing image-modality execution settings, without modifying them.
    execution=((ctx.config.get('image') or {}).get('node_first') or {}).get('edge_execution') or {}
    for start in range(0,len(views),capacity):
        group=views[start:start+capacity]
        images=[]
        for task in group:
            with Image.open(task['image']) as im: images.append(im.convert('RGB'))
        columns=min(2,len(group)); panels=[]; tasks=[]
        if settings.get('batch_layout','legacy')=='uniform':
            # Every panel = the same box (montage scaled to fit, centred) under a dark title
            # band with a large font, so no panel is padded to the widest one and labels stay
            # legible after API downscaling.
            from ..vision.vlm_images import fit_panel, label_font
            pw=int(settings.get('panel_width',1536)); ph=int(settings.get('panel_height',640))
            fpx=int(settings.get('title_font_px',36)); band=fpx+20; gap=12
            font=label_font(fpx)
            width,height=pw+gap,ph+band+gap
            canvas=Image.new('RGB',(columns*width-gap,math.ceil(len(group)/columns)*height-gap),'white')
            draw=ImageDraw.Draw(canvas)
            for i,(task,im) in enumerate(zip(group,images)):
                x,y=(i%columns)*width,(i//columns)*height
                draw.rectangle((x,y,x+pw-1,y+band-1),fill=(25,25,25))
                draw.text((x+12,y+(band-fpx)//2-2),f"Panel {i+1} | PAIR {task['task_id']}",fill='white',font=font)
                fitted=fit_panel(im,pw,ph)
                ox,oy=x+(pw-fitted.width)//2,y+band+(ph-fitted.height)//2
                canvas.paste(fitted,(ox,oy))
                draw.rectangle((x,y,x+pw-1,y+band+ph-1),outline=(150,150,150),width=2)
                panels.append({'panel_id':i+1,'pair_id':task['task_id'],'panel_bbox_xyxy':[x,y,x+pw,y+band+ph]})
                tasks.append({**task,'max_retries':execution.get('max_retries',2),'timeout':execution.get('request_timeout_seconds',60)})
        else:
            width=max(im.width for im in images); height=max(im.height for im in images)+40
            canvas=Image.new('RGB',(columns*width,math.ceil(len(group)/columns)*height),'white')
            draw=ImageDraw.Draw(canvas)
            for i,(task,im) in enumerate(zip(group,images)):
                x,y=(i%columns)*width,(i//columns)*height
                draw.text((x+8,y+10),f"Panel {i+1} | PAIR {task['task_id']}",fill='black')
                canvas.paste(im,(x,y+40))
                panels.append({'panel_id':i+1,'pair_id':task['task_id'],'panel_bbox_xyxy':[x,y,x+im.width,y+40+im.height]})
                tasks.append({**task,'max_retries':execution.get('max_retries',2),'timeout':execution.get('request_timeout_seconds',60)})
        ident=f'batch_{start//capacity:03d}'; path=root/f'{ident}.jpg';canvas.save(path,quality=95)
        batch={'batch_id':ident,'path':str(path),'tasks':tasks,'panels':panels}
        result=predict_batch((batch,entry,True,node_map))
        _save(root/f'{ident}.json',result)
        results.extend(result['results']);batches.append(batch);calls+=result['api_calls']
        for row in result['results']:
            for rel in row['relations']:
                edges.append({'subject':int(rel['subject'][1:]),'object':int(rel['object'][1:]),
                    'predicate':rel['predicate_raw'],'raw_predicate':rel['predicate_raw'],
                    'confidence':rel['edge_confidence'],'source':'vlm','pair_id':row['task_id']})
        _save(root/'vlm_results.json',{'results':results,'api_calls':calls})
    # Keep one edge per directed triple, retaining the strongest confidence.
    unique={}
    for edge in edges:
        key=(edge['subject'],edge['predicate'],edge['object'])
        if key not in unique or edge['confidence']>unique[key]['confidence']:unique[key]=edge
    edges=list(unique.values()); ctx.state['pc_edges']=edges
    summary={'method':'physical_view_vlm','nodes':len(nodes),'all_pairs':len(scores['pairs']),
        'selected_pairs':sum(r['selected'] for r in scores['pairs']),'pairs_with_views':len(views),
        'no_valid_view_pairs':len(failed),'batch_count':len(batches),'vlm_api_calls':calls,
        'vlm_failed_pairs':sum(r['status']=='failed' for r in results),
        'vlm_positive_pairs':sum(r['status']=='completed_positive' for r in results),
        'vlm_negative_pairs':sum(r['status']=='completed_negative' for r in results),
        'geometric_fallback_edges':len(fallback['edges']),'total_edges':len(edges)}
    _save(root/'combined_relations.json',{'edges':edges,'summary':summary})
    _save(root/'summary.json',summary)
    ctx.state['_last_summary']=f"physical/view/batch relations: {len(edges)} edges, {calls} VLM calls"
    ctx.state['_last_output']=summary
    return ctx
