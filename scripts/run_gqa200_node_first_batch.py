#!/usr/bin/env python3
"""Run a reproducible, resumable node-first GQA200 cohort with bounded API calls."""
from __future__ import annotations

import argparse
import copy
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omnisg import SceneGraph, parse
from omnisg.core.registry import get_operator
from omnisg.eval import evaluate
from omnisg.eval.converters.gqa200 import gqa200_to_graphs
from omnisg.eval.metrics import _assign_one_to_one, _node_grounding_iou
from omnisg.llm.client import LLMClient
from omnisg.vocab_mapping import map_prediction_file


def save(path: Path, value):
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(path)


def detection_metrics(pred, gt):
    weights, ious = {}, {}
    for i, p in enumerate(pred.nodes):
        for j, g in enumerate(gt.nodes):
            iou = _node_grounding_iou(p, g)
            if p.label.strip().lower() == g.label.strip().lower() and iou is not None and iou >= .5:
                weights[i,j] = 1 + iou
                ious[i,j] = iou
    pairs = _assign_one_to_one(len(pred.nodes), len(gt.nodes), weights)
    precision = len(pairs)/len(pred.nodes) if pred.nodes else 0
    recall = len(pairs)/len(gt.nodes) if gt.nodes else 0
    return {'criterion':'exact category + bbox IoU >= 0.5; one-to-one assignment',
            'predicted':len(pred.nodes),'gt':len(gt.nodes),'matched':len(pairs),
            'precision':precision,'recall':recall,
            'f1':2*precision*recall/(precision+recall) if precision+recall else 0,
            'matches':[{'pred_id':pred.nodes[i].id,'gt_id':gt.nodes[j].id,
                        'label':pred.nodes[i].label,'iou':ious[i,j]} for i,j in pairs]}


def install_api_limits(out: Path, workers: int):
    semaphore, lock = threading.BoundedSemaphore(workers), threading.Lock()
    local = threading.local()
    stats = {'active':0,'max_active':0}
    original_post, original_chat = LLMClient._post_chat, LLMClient.chat_json
    prefixes = [('You verify SAM3','sam3_verification'),('You discover objects','node_discovery'),('You audit an image','supplemental_discovery'),
                ('You refine proposed','grounding_refinement'),('You decide whether','duplicate_verification'),
                ('Judge the directly visible','relation_batch'),('Judge only the relation','relation_single'),
                ('Locate the requested','grounding'),('Jointly locate','grounding')]
    def chat(self, system, user, images=None, history=None):
        previous = getattr(local,'request',None)
        image_id = None
        for image in images or []:
            try:
                relative = Path(image).resolve().relative_to(out)
                image_id = relative.parts[0]
                break
            except ValueError:
                continue
        local.request = {'image_id':image_id,
                         'stage':next((name for prefix,name in prefixes if system.startswith(prefix)),'other')}
        try:
            return original_chat(self,system,user,images=images,history=history)
        finally:
            local.request = previous
    def post(self, payload):
        with semaphore:
            with lock:
                stats['active'] += 1
                stats['max_active'] = max(stats['max_active'],stats['active'])
            started = time.monotonic()
            record = {**(getattr(local,'request',None) or {}),
                      'at':datetime.now(timezone.utc).isoformat(), 'model':self.entry.get('name')}
            try:
                response = original_post(self,payload)
                record.update(status='success', usage=response.json().get('usage'))
                return response
            except Exception as exc:
                record.update(status='error',error_type=type(exc).__name__,usage=None)
                raise
            finally:
                record['wall_seconds'] = round(time.monotonic()-started,4)
                with lock:
                    stats['active'] -= 1
                    with (out/'api_usage.jsonl').open('a') as stream:
                        stream.write(json.dumps(record,ensure_ascii=False)+'\n')
    LLMClient.chat_json, LLMClient._post_chat = chat, post
    return stats


def aggregate_detection(rows):
    metrics = [row['node_detection_iou50'] for row in rows]
    n = sum(x['predicted'] for x in metrics)
    g = sum(x['gt'] for x in metrics)
    matched = sum(x['matched'] for x in metrics)
    return {'predicted':n,'gt':g,'matched':matched,
            'precision':matched/n if n else 0,'recall':matched/g if g else 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir',required=True)
    parser.add_argument('--dataset',choices=['gqa200','vg150'],default='gqa200')
    parser.add_argument('--test-annotations',default=None)
    parser.add_argument('--relations',default=str(ROOT/'datasets/VG150/annotations/rel.json'))
    parser.add_argument('--id-info',default=str(ROOT/'datasets/GQA200/GQA_200_ID_Info.json'))
    parser.add_argument('--image-root',default='datasets/GQA/images')
    parser.add_argument('--config',default=str(ROOT/'configs/config.yaml'))
    parser.add_argument('--model',default='gpt-5.6-luna')
    parser.add_argument('--n',type=int,default=100)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--workers',type=int,default=12)
    parser.add_argument('--api-workers',type=int,default=12)
    parser.add_argument('--image-retries',type=int,default=1)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--no-mapper',action='store_true')
    parser.add_argument('--sam3',action='store_true',help='Enable unified SAM3 matching after supplemental grounding.')
    parser.add_argument('--sam3-device',default='cuda')
    parser.add_argument('--sam3-checkpoint',default='checkpoints/sam3')
    parser.add_argument('--relation-backend',choices=['vlm','relate_anything'],default=None)
    parser.add_argument('--relation-device',default='cuda')
    parser.add_argument('--relation-checkpoint',default=str(ROOT/'.cache/relateanything/relsgg-vits16plus/model.pth'))
    args = parser.parse_args()
    if min(args.n,args.workers,args.api_workers)<=0 or args.image_retries<0:
        parser.error('n and worker counts must be positive; image-retries must be nonnegative')
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True,exist_ok=True)
    if args.dataset=='vg150':
        from omnisg.eval.converters.vg150 import vg150_to_graphs
        ids,gt_graphs,vocab,records=vg150_to_graphs(
            args.test_annotations or ROOT/'datasets/VG150/annotations/test.json',args.relations,sample=args.n,seed=args.seed)
        save(out/'vg150_annotation_index.json',records)
    else:
        ids, gt_graphs = gqa200_to_graphs(args.test_annotations or str(ROOT/'datasets/GQA200/GQA_200_Test.json'),args.id_info,sample=args.n,seed=args.seed)
    if len(ids)!=args.n or len(set(ids))!=args.n:
        raise ValueError('cohort does not contain the requested number of unique images')
    sources = {image_id:Path(args.image_root)/f'{image_id}.jpg' for image_id in ids}
    missing = [str(path) for path in sources.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f'missing cohort images: {missing[:5]}')
    gt_by_id = dict(zip(ids,gt_graphs))
    if args.dataset=='gqa200':
        info = json.loads(Path(args.id_info).read_text())
        vocab = {'labels':[x.strip().lower() for x in info['ind_to_classes'][1:]],
                 'predicates':[x.strip().lower() for x in info['ind_to_predicates'][1:]]}
        assert len(vocab['labels'])==200 and len(vocab['predicates'])==100
    prefix=args.dataset
    cohort_path = out/'experiment_manifest.json'
    if cohort_path.exists():
        previous = json.loads(cohort_path.read_text())
        if previous['image_ids']!=ids or previous['model']!=args.model or previous.get('dataset','gqa200')!=args.dataset:
            raise ValueError('existing directory has a different cohort/model; use a new out-dir')
        config = yaml.safe_load((out/'config_snapshot.yaml').read_text())
        if args.sam3 and not config['image']['node_first'].get('sam3_grounding',{}).get('enabled'):
            raise ValueError('existing snapshot has SAM3 disabled; use a new out-dir')
    else:
        config = yaml.safe_load(Path(args.config).read_text()) or {}
        config.setdefault('image',{})['pipeline_mode']='node_first_pairwise'
        node = config['image'].setdefault('node_first',{})
        for key in ('run_dir','force_stage','force_stages'):
            node.pop(key,None)
        object_vocabulary = node.setdefault('object_vocabulary',{})
        object_vocabulary.setdefault('enabled',False)
        object_vocabulary['path'] = str(out/f'{prefix}_vocab.json')
        if args.relation_backend:
            edge=node.setdefault('edge_prediction',{});edge['backend']=args.relation_backend
            edge.setdefault('relate_anything',{}).update(checkpoint=args.relation_checkpoint,
                device=args.relation_device,vocabulary_path=str(out/f'{prefix}_vocab.json'))
        if args.sam3:
            node.setdefault('sam3_grounding',{}).update(enabled=True,device=args.sam3_device,
                                                      checkpoint_dir=args.sam3_checkpoint)
        (out/'config_snapshot.yaml').write_text(yaml.safe_dump(config,sort_keys=False,allow_unicode=True))
        revision = os.environ.get('OMNISG_GIT_REVISION')
        if not revision:
            try:revision = subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.strip()
            except FileNotFoundError:revision = None
        save(cohort_path,{'created_at':datetime.now(timezone.utc).isoformat(),'model':args.model,'dataset':args.dataset,
                         'image_ids':ids,'n':args.n,'seed':args.seed,'image_workers':args.workers,
                         'api_workers':args.api_workers,'git_revision':revision})
    save(out/'image_ids.json',ids)
    save(out/f'{prefix}_vocab.json',vocab)
    save(out/f'{prefix}_gt.json',[g.model_dump(mode='json',exclude_none=True) for g in gt_graphs])
    print(f'PREPARED samples={len(ids)} image_workers={args.workers} api_workers={args.api_workers} out={out}',flush=True)
    if args.prepare_only:
        return 0
    get_operator('node_first_discovery')  # Warm lazy registry before spawning image threads.
    sam3_config = config['image']['node_first'].get('sam3_grounding',{})
    if sam3_config.get('enabled'):
        from omnisg.vision.sam3_backend import segment_concept, pick_device
        preflight_start=time.monotonic()
        # Fail before any VLM requests if weights or GPU inference are unavailable.
        instances=segment_concept(str(sources[ids[0]]),'person',
            score_threshold=sam3_config.get('score_threshold',.5),device=sam3_config.get('device','auto'),
            checkpoint_dir=sam3_config.get('checkpoint_dir'))
        save(out/'sam3_preflight.json',{'status':'success','device':pick_device(sam3_config.get('device','auto')),
            'instances':len(instances),'wall_seconds':round(time.monotonic()-preflight_start,3)})
        print('SAM3_PREFLIGHT_SUCCESS',flush=True)
    edge_config=config['image']['node_first'].get('edge_prediction',{})
    if edge_config.get('backend')=='relate_anything':
        from omnisg.operators.image_relate_anything import _get_model, _LOCK
        tick=time.monotonic()
        with _LOCK:
            relation_model,predicate_names=_get_model(edge_config.get('relate_anything',{}))
        save(out/'relate_anything_preflight.json',{'status':'success','predicates':len(predicate_names),
            'device':edge_config['relate_anything'].get('device'),'wall_seconds':round(time.monotonic()-tick,3)})
        print('RELATE_ANYTHING_PREFLIGHT_SUCCESS',flush=True)
    stats = install_api_limits(out,args.api_workers)
    previous_summary = json.loads((out/'batch_summary.json').read_text()) if (out/'batch_summary.json').exists() else {}
    results = {s['image_id']:s for s in previous_summary.get('samples',[]) if s['status']=='success'}
    # Read back complete graph files before considering an image finished.
    for image_id in list(results):
        try: SceneGraph.from_json(str(out/image_id/'scene_graph.json'))
        except Exception: del results[image_id]
    started = time.monotonic()
    def run_image(image_id):
        directory = out/image_id
        directory.mkdir(exist_ok=True)
        gt = gt_by_id[image_id]
        save(directory/'gt_scene_graph.json',gt.model_dump(mode='json',exclude_none=True))
        clock = time.monotonic()
        def progress(_ctx,step):
            if step.status in {'done','error'}:
                print(f'STEP image_id={image_id} step={step.id} status={step.status}',flush=True)
        error = None
        for attempt in range(args.image_retries+1):
            image_config = copy.deepcopy(config)
            node = image_config['image']['node_first']
            node['run_dir'] = str(directory)
            if attempt and (directory/'manifest.json').exists():
                failed = json.loads((directory/'manifest.json').read_text()).get('failed_stages',[])
                if failed: node['force_stage'] = failed[0]
            try:
                graph = parse(str(sources[image_id]),model=args.model,config=image_config,on_step=progress)
                graph.to_json(str(directory/'scene_graph.json'))
                save(directory/'evaluation_exact.json',evaluate(graph,gt,match='closed' if args.dataset=='vg150' else 'exact',vocab=vocab))
                detection = detection_metrics(graph,gt)
                save(directory/'node_detection_iou50.json',detection)
                manifest = json.loads((directory/'manifest.json').read_text())
                stages = {stage:json.loads((directory/f'{stage}_summary.json').read_text()) for stage in manifest['completed_stages']}
                proposals = json.loads((directory/'04_pair_proposal_records.json').read_text())['data']
                edges = json.loads((directory/'06_edge_results.json').read_text())['data']
                supplemental = json.loads((directory/'02e_supplemental_discovery.json').read_text())['data']
                return {'image_id':image_id,'status':'success','nodes':len(graph.nodes),'edges':len(graph.edges),
                        'primary_nodes':sum(n.discovery_source=='primary' for n in graph.nodes),
                        'supplemental_nodes':sum(n.discovery_source=='supplemental' for n in graph.nodes),
                        'stage_vlm_calls':{k:v.get('model_api_call_count',0) for k,v in stages.items()},
                        'vlm_calls':sum(v.get('model_api_call_count',0) for v in stages.values()),
                        'selected_pairs':sum(p['selected'] for p in proposals),
                        'relation_batches':len(edges.get('batches',[])),
                        'failed_edge_tasks':sum(r['status']=='failed' for r in edges['results']),
                        'node_detection_iou50':detection,'image_attempts':attempt+1,
                        'sam3_grounding':supplemental.get('sam3_grounding',{}),
                        'wall_seconds':round(time.monotonic()-clock,2)}
            except Exception as exc:
                error = f'{type(exc).__name__}: {str(exc)[:400]}'
                print(f'IMAGE_RETRY image_id={image_id} attempt={attempt+1} error={error}',flush=True)
        return {'image_id':image_id,'status':'failed','error':error,'wall_seconds':round(time.monotonic()-clock,2)}
    def write_summary(status):
        rows = [results[i] for i in ids if i in results]
        successful = [r for r in rows if r['status']=='success']
        summary = {'status':status,'dataset':args.dataset,'model':args.model,'requested':len(ids),
                   'image_workers':args.workers,'global_api_workers':args.api_workers,
                   'completed':len(successful),'failed':sum(r['status']=='failed' for r in rows),
                   'pending':len(ids)-len(rows),'wall_seconds':round(time.monotonic()-started,2),
                   'max_active_api_requests':stats['max_active'],'samples':rows}
        if successful:
            summary.update(total_nodes=sum(r['nodes'] for r in successful),
                           total_edges=sum(r['edges'] for r in successful),
                           pipeline_vlm_calls=sum(r['vlm_calls'] for r in successful),
                           total_relation_api_calls=sum(r['stage_vlm_calls']['edge_prediction'] for r in successful),
                           total_selected_pairs=sum(r['selected_pairs'] for r in successful),
                           total_relation_batches=sum(r['relation_batches'] for r in successful),
                           failed_edge_tasks=sum(r['failed_edge_tasks'] for r in successful),
                           aggregate_node_detection_iou50=aggregate_detection(successful))
            sam3_rounds=[r for image in successful for r in image.get('sam3_grounding',{}).get('rounds',[])]
            if sam3_rounds:
                summary['sam3_grounding']={key:sum(r.get(key,0) for r in sam3_rounds) for key in
                    ['sam3_concept_calls','sam3_cache_hits','matched_nodes','adopted_sam3','vlm_refined',
                     'fallback_vlm','verification_nodes','verification_api_calls']}
        save(out/'batch_summary.json',summary)
        return summary
    write_summary('running')
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs={pool.submit(run_image,i):i for i in ids if i not in results}
        for future in as_completed(jobs):
            image_id = jobs[future]
            results[image_id] = future.result()
            summary = write_summary('running')
            print(f'IMAGE_DONE image_id={image_id} status={results[image_id]["status"]} completed={summary["completed"]}/{len(ids)} failed={summary["failed"]}',flush=True)
    summary = write_summary('evaluating')
    successful_ids = [i for i in ids if results[i]['status']=='success']
    if not successful_ids:
        write_summary('failed')
        return 1
    pred = [json.loads((out/i/'scene_graph.json').read_text()) for i in successful_ids]
    gt = [gt_by_id[i].model_dump(mode='json',exclude_none=True) for i in successful_ids]
    save(out/f'{prefix}_pred.json',pred)
    save(out/f'{prefix}_gt_evaluated.json',gt)
    report = evaluate(pred,gt,match='closed' if args.dataset=='vg150' else 'exact',vocab=vocab)
    save(out/'report_exact.json',report)
    summary['sgdet_recall_raw'] = report['protocols']['sgdet']['recall']
    mapper_enabled = config.get('evaluation',{}).get('mapper',{}).get('enabled',False)
    if mapper_enabled and not args.no_mapper and args.dataset=='gqa200':
        mapped_path = out/'gqa200_pred_mapped.json'
        if mapped_path.exists():
            # Do not silently reuse mapped predictions after a partial cohort resumes.
            previous_mapped = json.loads(mapped_path.read_text())
            if len(previous_mapped)!=len(pred):
                mapped_path = out/f'gqa200_pred_mapped_n{len(pred)}.json'
        if not mapped_path.exists():
            map_prediction_file(out/'gqa200_pred.json',mapped_path,out/'gqa200_vocab.json',
                                device='cpu',node_threshold=.45,relation_threshold=.40)
        mapped = json.loads(mapped_path.read_text())
        mapped_report = evaluate(mapped,gt,match='exact',vocab=vocab)
        save(out/'report_exact_mapped.json',mapped_report)
        for image_id,p,g in zip(successful_ids,mapped,gt):
            save(out/image_id/'scene_graph_mapped.json',p)
            save(out/image_id/'evaluation_exact_mapped.json',evaluate(p,g,match='exact',vocab=vocab))
        summary['mapper']={'status':'completed','prediction':str(mapped_path),'sgdet_recall':mapped_report['protocols']['sgdet']['recall']}
    usage_file = out/'api_usage.jsonl'
    if usage_file.exists():
        records = [json.loads(line) for line in usage_file.read_text().splitlines()]
        usage = {'requests_logged':len(records),'requests_with_usage':0,'prompt_tokens':0,
                 'cached_prompt_tokens':0,'completion_tokens':0,'reasoning_tokens':0}
        for record in records:
            values = record.get('usage')
            if not values: continue
            usage['requests_with_usage'] += 1
            usage['prompt_tokens'] += values.get('prompt_tokens',0)
            usage['completion_tokens'] += values.get('completion_tokens',0)
            usage['cached_prompt_tokens'] += (values.get('prompt_tokens_details') or {}).get('cached_tokens',0)
            usage['reasoning_tokens'] += (values.get('completion_tokens_details') or {}).get('reasoning_tokens',0)
        summary['api_usage']=usage
        save(out/'api_usage_summary.json',usage)
    summary['status']='complete' if len(successful_ids)==len(ids) else 'incomplete'
    summary['wall_seconds']=round(time.monotonic()-started,2)
    save(out/'batch_summary.json',summary)
    print('BATCH_FINISHED '+json.dumps({k:v for k,v in summary.items() if k!='samples'},ensure_ascii=False),flush=True)
    return 0 if summary['status']=='complete' else 1


if __name__=='__main__':
    raise SystemExit(main())
