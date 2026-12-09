#!/usr/bin/env python3
"""Standalone SigLIP2 node consistency for point clouds, images and video tracks."""
import argparse,json,os,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from omnisg.eval.node_consistency.io import write_json
from omnisg.eval.node_consistency.runner import prepare,relocate_prepared,score_prepared
from omnisg.eval.node_consistency.encoder import SiglipEncoder,MODEL,REVISION


def main():
    p=argparse.ArgumentParser(description=__doc__)
    inputs=p.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--predictions');inputs.add_argument('--prepared-inputs')
    p.add_argument('--images-root');p.add_argument('--artifacts-root');p.add_argument('--output-dir',required=True)
    p.add_argument('--model',default=MODEL);p.add_argument('--revision')
    p.add_argument('--batch-size',type=int,default=8);p.add_argument('--device',default='auto')
    p.add_argument('--dtype',choices=['auto','float32','float16','bfloat16'],default='auto')
    p.add_argument('--threshold',type=float);p.add_argument('--aggregation',choices=['mean','max','median'],default='mean')
    p.add_argument('--max-views',type=int,default=3);p.add_argument('--crop-margin',type=float,default=.1)
    p.add_argument('--image-threshold',type=float);p.add_argument('--video-threshold',type=float)
    p.add_argument('--3d-threshold',dest='pointcloud_threshold',type=float)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--min-visible-pixels',type=int,default=1);p.add_argument('--limit-nodes-per-scene',type=int)
    p.add_argument('--save-visualizations',action='store_true');p.add_argument('--save-native-logits',action='store_true')
    p.add_argument('--prepare-only',action='store_true');p.add_argument('--local-files-only',action='store_true')
    p.add_argument('--verify-reproducibility',action='store_true');p.add_argument('--cache-dir')
    args=p.parse_args()
    if args.prepare_only and args.prepared_inputs:p.error('prepare-only requires predictions')
    if args.prepared_inputs and any(v is not None for v in [args.images_root,args.artifacts_root,args.limit_nodes_per_scene]):
        p.error('prepared inputs already fix view selection; apply these options during preparation')
    # Existing cache convention; no registry, API client, GT reader or inference pipeline.
    cache=Path(os.environ.get('HF_HOME', Path.home()/'.cache'/'huggingface'))
    os.environ.setdefault('HF_HOME',str(cache));os.environ.setdefault('HF_HUB_CACHE',str(cache/'hub'))
    out=Path(args.output_dir).expanduser().resolve();out.mkdir(parents=True,exist_ok=args.resume)
    if not args.resume or not (out/'cli_arguments.json').exists():write_json(out/'cli_arguments.json',vars(args))
    started=time.monotonic()
    write_json(out/'run_status.json',{'status':'running'})
    try:
        if args.resume and (out/'prepared_nodes.json').exists():
            previous=json.loads((out/'cli_arguments.json').read_text())
            current=vars(args)
            for key in ['predictions','model','revision','dtype','crop_margin','max_views']:
                if previous.get(key)!=current.get(key):raise ValueError(f'resume config mismatch: {key}')
            payload=json.loads((out/'prepared_nodes.json').read_text())
        elif args.prepared_inputs:
            payload=json.loads(Path(args.prepared_inputs).read_text())
            payload=relocate_prepared(payload,out)
            write_json(out/'prepared_nodes.json',payload)
        else:
            payload=prepare(args.predictions,out,args.images_root,args.artifacts_root,
                args.crop_margin,args.max_views,args.min_visible_pixels,args.limit_nodes_per_scene)
        if args.prepare_only:
            summary={'status':'prepared','nodes':len(payload['nodes']),
                'nodes_with_images':sum(bool(r['prepared_views']) for r in payload['nodes']),
                'views':sum(len(r['prepared_views']) for r in payload['nodes']),
                'model_load_count':0,'model_inference':False}
        else:
            def make_encoder():
                encoder=SiglipEncoder(args.model,args.revision,
                args.device,args.dtype,args.batch_size,args.cache_dir,args.local_files_only,args.save_native_logits)
                encoder.embedding_cache_dir=out/'embedding_cache'
                return encoder
            summary=score_prepared(payload,out,make_encoder,
                args.aggregation,args.threshold,args.save_visualizations,args.verify_reproducibility,
                {k:v for k,v in [('image',args.image_threshold),('video',args.video_threshold),('pointcloud',args.pointcloud_threshold)] if v is not None},args.resume)
            summary['status']='complete'
        run={'status':summary['status'],'wall_seconds':time.monotonic()-started,'resume':args.resume}
        history_path=out/'run_history.json'
        history=json.loads(history_path.read_text()) if history_path.exists() else []
        history.append(run);write_json(history_path,history)
        write_json(out/'run_status.json',run)
        print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    except Exception as exc:
        write_json(out/'run_status.json',{'status':'failed','error':f'{type(exc).__name__}: {exc}',
            'wall_seconds':time.monotonic()-started})
        raise


if __name__=='__main__':main()
