"""3D physical proposals and visibility-aware renders for Relate Anything."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
from .image_relate_anything import predict_relations, predicates_from_config
from .pc_relation_pipeline import _save
from ..vision.pc_pair_scoring import score_instance_pairs, select_instance_pairs


def projected_pair_nodes(index_map, ownership, a, b):
    """Use the same original-pixel xywh contract as the image adapter."""
    valid=index_map>=0
    pix=np.full(index_map.shape,-1,dtype=np.int32)
    pix[valid]=ownership[index_map[valid]]
    rows=[]
    for ident in (a,b):
        yy,xx=np.nonzero(pix==ident)
        if not len(xx):return None
        rows.append({'id':f'n{ident}','grounding':{'bbox':[
            int(xx.min()),int(yy.min()),int(xx.max()-xx.min()+1),int(yy.max()-yy.min()+1)]}})
    return rows


def predict_pointcloud_relate_anything(ctx):
    from .pc_graph import _stats, geometric_pair_fallback, _pair_crop
    from ..vision.relationship_views import PairViewSelector
    from ..vision.textured_renderer import find_textured_obj,load_textured_mesh,render_textured_mesh_view
    cfg=ctx.config['pointcloud']
    settings=cfg['relationship_prediction']
    model_cfg=settings['relate_anything']
    vocabulary=predicates_from_config(model_cfg)
    data=ctx.state['pc'];instances=ctx.state['instances']
    root=Path(ctx.state['pc_dir'])/'relation_prediction'
    root.mkdir(parents=True,exist_ok=True)
    threshold=float(settings.get('score_threshold',.5))
    if not 0<=threshold<=1:raise ValueError('invalid physical score threshold')
    scores=score_instance_pairs(data['points'],instances,cfg.get('physical_pair_scoring'))
    select_instance_pairs(scores,threshold,settings.get('top_k_per_node'))
    _save(root/'physical_pair_scores.json',scores)
    selected=[r for r in scores['pairs'] if r['selected']]
    predictor=predict_relations
    worker_python=model_cfg.get('python_executable')
    if worker_python and selected:
        import subprocess,atexit
        worker=subprocess.Popen([worker_python,'-u','scripts/relate_anything_worker.py'],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        atexit.register(worker.terminate)
        def predictor(image,nodes,proposals,config):
            worker.stdin.write(json.dumps({'image':image,'nodes':nodes,
                'proposals':proposals,'config':config})+'\n')
            worker.stdin.flush()
            response_line=worker.stdout.readline()
            if not response_line:
                raise RuntimeError(f'Relate Anything worker exited: {worker.poll()}')
            response=json.loads(response_line)
            if response.get('error'):raise RuntimeError(response['error'])
            return response['results'],response['stats']
    print(f"physical proposals: {len(selected)}/{len(scores['pairs'])}",flush=True)
    ctx.state['inst_stats']=_stats(data,instances)
    ctx.state['pc_physical_pairs']=scores
    mesh=load_textured_mesh(str(find_textured_obj(ctx.source_file)))
    if not np.allclose(data['points'][:len(mesh.vertices)],mesh.vertices,atol=.01):
        raise ValueError('mesh vertices do not correspond to point indices')
    view_cfg=cfg['relationship_view_selection']
    if view_cfg.get('method')!='visibility_aware':
        raise ValueError('3D Relate Anything requires visibility_aware pair selection')
    selector=PairViewSelector(data['points'],data['faces'],view_cfg)
    ownership=ctx.state['instance_of_point']
    edges=[];failed=[];records=[]
    for number,row in enumerate(selected):
        a,b=int(row['node_a'][1:]),int(row['node_b'][1:])
        directory=root/row['pair_id'];directory.mkdir(exist_ok=True)
        poses,report=selector.select(instances[a]['point_idx'],instances[b]['point_idx'])
        _save(directory/'view_selection.json',report)
        chosen=None
        for rank,pose in enumerate(poses):
            rgb,index,depth,face=render_textured_mesh_view(mesh,data['faces'],
                np.asarray(pose['pos']),np.asarray(pose['target']),width=768,height=768)
            boxes=projected_pair_nodes(index,ownership,a,b)
            if boxes is None:continue
            image=directory/'rgb.png';Image.fromarray(rgb).save(image)
            np.savez_compressed(directory/'render_maps.npz',point_index=index,depth=depth,face_id=face)
            # Annotated visualization is for inspection; the model receives raw RGB + boxes.
            import copy
            child=copy.copy(ctx);child.state=dict(ctx.state);child.config=copy.deepcopy(ctx.config)
            child.config['pointcloud']['relationship_view_selection']={'method':'original'}
            child.state['views']=[{'path':str(image),'index_map':index}]
            child.state['pc_dir']=str(directory)
            annotated=_pair_crop(child,a,b)
            chosen=(image,boxes,annotated,rank);break
        if chosen is None:
            failed.append((a,b))
            record={'pair_id':row['pair_id'],'status':'no_valid_view'}
        else:
            image,boxes,annotated,rank=chosen
            results,stats=predictor(str(image),boxes,[row],model_cfg)
            _save(directory/'prediction.json',{'results':results,'stats':stats,
                  'nodes':boxes,'pose_rank':rank,'annotated_image':annotated})
            record={'pair_id':row['pair_id'],'status':'predicted','results':results}
            for result in results:
                for relation in result['relations']:
                    if relation['predicate_raw']=='none':continue
                    edges.append({'subject':int(relation['subject'][1:]),
                        'object':int(relation['object'][1:]),'predicate':relation['predicate_raw'],
                        'raw_predicate':relation['predicate_raw'],'confidence':relation['edge_confidence'],
                        'source':'relate_anything','pair_id':row['pair_id']})
        records.append(record)
        _save(root/'progress.json',{'completed_pairs':number+1,'selected_pairs':len(selected),
            'pairs_with_views':sum(r['status']=='predicted' for r in records),
            'no_valid_view_pairs':len(failed),'relate_anything_edges':len(edges)})
        print(f"relations {number+1}/{len(selected)}: {record['status']}",flush=True)
    fallback=geometric_pair_fallback(ctx,failed)
    # Keep fallback restricted to the same fixed predicate vocabulary.
    fallback_edges=[e for e in fallback['edges'] if e['predicate'] in vocabulary and e['predicate']!='none']
    edges.extend(fallback_edges)
    unique={}
    for edge in edges:
        key=(edge['subject'],edge['predicate'],edge['object'])
        if key not in unique or edge['confidence']>unique[key]['confidence']:unique[key]=edge
    if worker_python and selected:
        worker.stdin.close();worker.wait()
    ctx.state['pc_edges']=list(unique.values())
    summary={'backend':'relate_anything','predicate_count':len(vocabulary),
        'nodes':len(instances),'selected_pairs':len(selected),'all_pairs':len(scores['pairs']),
        'pairs_with_views':len(selected)-len(failed),'no_valid_view_pairs':len(failed),
        'model_api_calls':0,'model_forward_count':len(selected)-len(failed),
        'geometric_fallback_edges':len(fallback_edges),'total_edges':len(unique)}
    _save(root/'results.json',{'pairs':records,'summary':summary})
    _save(root/'geometric_fallback.json',fallback)
    _save(root/'summary.json',summary)
    ctx.state['_last_output']=summary
    ctx.state['_last_summary']=f"Relate Anything: {len(unique)} edges; no VLM API calls"
    return ctx
