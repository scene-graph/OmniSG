"""Prepare and score independent evaluation artifacts across three modalities."""
from __future__ import annotations
import copy
import math
import shutil
import time
from pathlib import Path
import json
from .io import read_scenes,write_json,digest
from .images import ViewBuilder
from .metrics import aggregate_scores,summarize,scan_thresholds
from .reporting import export_reports
from .encoder import TEXT_TEMPLATE,label_prompt


def prepare(predictions,output,images_root=None,artifacts_root=None,margin=.1,max_views=3,
            min_visible_pixels=1,limit_nodes_per_scene=None):
    if not math.isfinite(margin) or margin<0:raise ValueError('crop margin must be finite/nonnegative')
    if max_views is not None and max_views<1:raise ValueError('max_views must be positive')
    if min_visible_pixels<1:raise ValueError('min_visible_pixels must be positive')
    if limit_nodes_per_scene is not None and limit_nodes_per_scene<1:raise ValueError('node limit must be positive')
    scenes=read_scenes(predictions,images_root,artifacts_root)
    rows=[];metadata=[]
    for index,scene in enumerate(scenes):
        nodes=scene['graph']['nodes']
        if limit_nodes_per_scene:nodes=nodes[:limit_nodes_per_scene]
        meta={k:v for k,v in scene.items() if k!='graph'}
        meta.update(original_num_nodes=len(scene['graph']['nodes']),num_requested_nodes=len(nodes))
        metadata.append(meta)
        builder=ViewBuilder(scene,Path(output)/'images'/f'scene_{index:04d}',margin,max_views,min_visible_pixels)
        try:
            for node in nodes:
                label=node.get('label')
                grounding=node.get('grounding') or {}
                bbox=grounding.get('bbox3d') if scene['modality']=='pointcloud' else (
                    [{'frame':r['frame'],'bbox':r.get('bbox')} for r in grounding.get('track',[])] if scene['modality']=='video' else grounding.get('bbox'))
                row={'scene_id':scene['scene_id'],'physical_scene_id':scene['physical_scene_id'],
                    'node_id':node['id'],'track_id':node.get('track_id'),'modality':scene['modality'],
                    'predicted_label':label,'predicted_bbox':copy.deepcopy(bbox),
                    'prediction_path':scene['prediction_path'],'prediction_sha256':scene['prediction_sha256'],
                    'prepared_views':[],'rejected_views':[],'error':None}
                if not isinstance(label,str) or not label.strip():row['error']='invalid_predicted_label'
                else:
                    try:row['prepared_views'],row['rejected_views']=builder.build(node)
                    except (OSError,ValueError,KeyError,TypeError) as exc:row['error']=f'{type(exc).__name__}: {exc}'
                rows.append(row)
                print(f"prepared {scene['scene_id']}/{node['id']}: {len(row['prepared_views'])} views",flush=True)
        finally:builder.close()
        if digest(scene['prediction_path'])!=scene['prediction_sha256']:
            raise RuntimeError('prediction file changed during preparation')
    payload={'schema_version':'1','kind':'node_image_text_consistency_prepared','scenes':metadata,'nodes':rows,
        'preprocessing':{'crop_margin':margin,'max_views':max_views,'min_visible_pixels':min_visible_pixels,
            'background_rgb':[128,128,128],'square_padding':True,'new_camera_selection':False,
            'view_selection':'video temporal bins with area/focus ranking; 3D visible area; never similarity rank'},
        'text_template':TEXT_TEMPLATE}
    write_json(Path(output)/'prepared_nodes.json',payload)
    return payload


def relocate_prepared(payload,output):
    payload=copy.deepcopy(payload);images=Path(output)/'images';images.mkdir(parents=True,exist_ok=True)
    for row in payload['nodes']:
        for view in row['prepared_views']:
            src=Path(view['image_path'])
            if digest(src)!=view['prepared_sha256']:raise ValueError('prepared image hash changed')
            dest=images/(view['prepared_sha256']+'.png')
            if src.resolve()!=dest.resolve() and not dest.exists():shutil.copyfile(src,dest)
            view['image_path']=str(dest.resolve())
    return payload


def score_prepared(payload,output,encoder_factory,aggregation='mean',threshold=None,
                   visualize=False,verify_reproducibility=False,modality_thresholds=None,resume=False):
    modality_thresholds=modality_thresholds or {}
    for value in modality_thresholds.values():aggregate_scores([],aggregation,value)
    aggregate_scores([],aggregation,threshold)  # validate even if every image is missing
    if payload.get('kind')!='node_image_text_consistency_prepared':raise ValueError('not prepared consistency input')
    output=Path(output);rows=copy.deepcopy(payload['nodes']);scenes=payload['scenes']
    tasks=[]
    for i,row in enumerate(rows):
        row.update(aggregate_scores([],aggregation,modality_thresholds.get(row['modality'],threshold)),aggregation=aggregation,
                   image_paths=[],per_view_similarity=[])
        if row.get('error'):
            row['evaluation_status']='error';continue
        for view in row['prepared_views']:
            try:
                if digest(view['image_path'])!=view['prepared_sha256']:raise ValueError('prepared image hash changed')
                tasks.append((i,view))
            except OSError as exc:
                row['rejected_views'].append({'view_id':view['view_id'],'reason':str(exc)})
    encoder=None;runtime={'model_load_count':0,'reason':'no valid images'};repro=None
    if tasks:
        encoder=encoder_factory()
        paths=[v['image_path'] for _,v in tasks]
        texts=[label_prompt(rows[i]['predicted_label']) for i,_ in tasks]
        # Cache is bound to exact weights, dtype, prompt and prepared image content.
        signature={'runtime':{k:encoder.runtime_report().get(k) for k in ['model','revision','dtype','device','native_logits','local_model_files']},'template':TEXT_TEMPLATE,'encoder_code_sha256':digest(Path(__file__).with_name('encoder.py'))}
        checkpoint=output/'score_checkpoint.json'
        cached=json.loads(checkpoint.read_text()) if resume and checkpoint.exists() else {'signature':signature,'scores':{}}
        if cached['signature']!=signature:raise ValueError('resume model/config mismatch')
        import hashlib
        keys=[hashlib.sha256((view['prepared_sha256']+text).encode()).hexdigest() for (_,view),text in zip(tasks,texts)]
        for offset in range(0,len(tasks),32):
            missing=[j for j in range(offset,min(offset+32,len(tasks))) if keys[j] not in cached['scores']]
            if missing:
                batch_scores=encoder.score([paths[j] for j in missing],[texts[j] for j in missing])
                for j,score in zip(missing,batch_scores):cached['scores'][keys[j]]=score
                write_json(checkpoint,cached)
        scores=[cached['scores'][key] for key in keys]
        if len(scores)!=len(tasks):raise ValueError('encoder returned incorrect score count')
        for (i,view),score in zip(tasks,scores):
            rows[i]['per_view_similarity'].append({**view,**score})
        if verify_reproducibility:
            # Real second forwards with cold caches, sharing the same loaded model.
            encoder.text_cache.clear();encoder.image_cache.clear()
            disk_cache=getattr(encoder,'embedding_cache_dir',None)
            encoder.embedding_cache_dir=None
            repeated=encoder.score(paths,texts)
            encoder.embedding_cache_dir=disk_cache
            delta=max(abs(a['cosine_similarity']-b['cosine_similarity']) for a,b in zip(scores,repeated))
            repro={'cold_cache_repeat':True,'model_load_count':1,'max_absolute_cosine_difference':delta,
                   'tolerance':1e-5,'passed':delta<=1e-5}
            if not repro['passed']:raise RuntimeError(f'nonreproducible similarities: {repro}')
        runtime=encoder.runtime_report()
    for row in rows:
        values=[v['cosine_similarity'] for v in row['per_view_similarity']]
        if row['evaluation_status']!='error':row.update(aggregate_scores(values,aggregation,row['threshold_used']))
        if not values and row['evaluation_status']!='error':
            statuses=[v.get('status') for v in row.get('rejected_views',[])]
            row['evaluation_status']=('image_load_error' if 'image_load_error' in statuses else 'invalid_crop' if 'invalid_crop' in statuses else 'no_valid_view' if 'no_valid_view' in statuses else 'missing_image' if not row['prepared_views'] else 'no_valid_view')
        row['image_paths']=[v['image_path'] for v in row['per_view_similarity']]
    scene_rows,summary=summarize(rows,scenes,threshold)
    for modality,stats in summary['by_modality'].items():stats['threshold_used']=modality_thresholds.get(modality,threshold)
    summary.update(modality_thresholds=modality_thresholds,aggregation=aggregation,model=runtime.get('model'),model_revision=runtime.get('revision'),
        reproducibility_check=repro,score_interpretation='continuous cosine, not correctness probability or GT accuracy')
    # Integrity check: model scoring cannot modify prediction files.
    for scene in scenes:
        if Path(scene['prediction_path']).exists() and digest(scene['prediction_path'])!=scene['prediction_sha256']:
            raise RuntimeError('prediction file changed during scoring')
    export_reports(output,rows,scene_rows,summary,scan_thresholds(rows,scenes),visualize)
    history_path=output/'runtime_history.json'
    history=json.loads(history_path.read_text()) if history_path.exists() else []
    history.append({'resume':resume,'runtime':runtime})
    write_json(history_path,history)
    write_json(output/'model_runtime.json',runtime)
    code_hashes={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')}
    write_json(output/'manifest.json',{'schema_version':'1','code_sha256':code_hashes,'scenes':scenes,'preprocessing':payload['preprocessing'],
        'text_template':TEXT_TEMPLATE,'aggregation':aggregation,'threshold':threshold,'modality_thresholds':modality_thresholds,'model':runtime})
    return summary
