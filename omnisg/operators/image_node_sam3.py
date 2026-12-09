"""Unified SAM3 proposals after supplemental grounding, before duplicate checks."""
from __future__ import annotations
import hashlib
import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from ..eval.metrics import _assign_one_to_one
from ..llm import LLMClient
from ..vision import sam3_backend, rle

_SAM3_LOCK = threading.Lock()
SAM3_VERIFY_SYSTEM = '''You verify SAM3 grounding proposals against VLM instance boxes. Each numbered panel shows the SAME target: red is its previous VLM box, blue is the proposed SAM3 box, and yellow boxes are other same-class instances. Match the target's class, referring expression and visible attributes, not just a plausible object of that class. Never move two distinct targets onto the same physical instance. Prefer the blue box only when it correctly identifies the requested instance and tightly covers it. Otherwise retain the red box, correct the box, or return ambiguous. Do not invent nodes or change their labels. Return every target temp_id exactly once as strict JSON: {"results":[{"temp_id":"candidate_0001","action":"keep_vlm","confidence":0.9,"reason":"..."}]}. Allowed actions: keep_vlm, use_sam3, refine, ambiguous. For refine also return bbox_1000=[x0,y0,x1,y1] normalized to the clean ORIGINAL image, not panel coordinates. Confidence must be finite and between 0 and 1.'''


def _save(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2));temp.replace(path)


def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/union if union>0 else 0


def _box(box,width,height):
    if not isinstance(box,(list,tuple)) or len(box)!=4:return None
    try:box=[float(x) for x in box]
    except (ValueError,TypeError):return None
    if not all(math.isfinite(x) for x in box):return None
    box=[max(0,min(x,width if i%2==0 else height)) for i,x in enumerate(box)]
    return box if box[2]>box[0] and box[3]>box[1] else None


def _proposals(source,label,cfg,cache,width,height,bbox_xyxy=None):
    box=_box(bbox_xyxy,width,height) if bbox_xyxy is not None else None
    if bbox_xyxy is not None and box is None:raise ValueError('invalid SAM3 box prompt')
    fingerprint=hashlib.sha256(json.dumps({'image':hashlib.sha256(Path(source).read_bytes()).hexdigest(),
        'label':label,'threshold':cfg.get('score_threshold',.5),'checkpoint':cfg.get('checkpoint_dir'),
        'version':2,'prompt_bbox_xyxy':box},sort_keys=True).encode()).hexdigest()
    path=cache/f'{fingerprint}.json'
    if path.exists():return json.loads(path.read_text())['instances'],True
    # One resident GPU model, no overlapping model inference across image workers.
    with _SAM3_LOCK:
        instances=sam3_backend.segment_concept(source,label,score_threshold=float(cfg.get('score_threshold',.5)),
            device=cfg.get('device','auto'),checkpoint_dir=cfg.get('checkpoint_dir'),**({'bbox_xyxy':box} if box is not None else {}))
    rows=[]
    for inst in instances:
        instance_box=_box(inst['box'],width,height);score=float(inst['score'])
        if instance_box is None or not math.isfinite(score) or score<float(cfg.get('score_threshold',.5)):continue
        rows.append({'bbox_xyxy':instance_box,'score':score,'mask_rle':rle.encode_mask(inst['mask'])})
    _save(path,{'label':label,'fingerprint':fingerprint,'prompt_bbox_xyxy':box,'instances':rows})
    return rows,False


def _pool(labels,source,cfg,cache,width,height,targets=None):
    import numpy as np
    pool=[];calls=hits=0
    prompts=targets if targets is not None else [(label,None,None) for label in labels]
    for label,box,target_id in prompts:
        rows,reused=_proposals(source,label,cfg,cache,width,height,box);hits+=int(reused);calls+=int(not reused)
        for row in rows:
            match=None
            for existing in pool:
                if iou(row['bbox_xyxy'],existing['bbox_xyxy'])<.95:continue
                if row['mask_rle']==existing['mask_rle']:match=existing;break
                a,b=rle.decode_mask(row['mask_rle']),rle.decode_mask(existing['mask_rle'])
                union=np.logical_or(a,b).sum()
                if union and np.logical_and(a,b).sum()/union>=.95:match=existing;break
            if match is None:
                match={**row,'instance_id':f'sam3_{len(pool)+1:04d}','scores_by_label':{},'prompt_target_ids':[]}
                pool.append(match)
            match['scores_by_label'][label]=max(row['score'],match['scores_by_label'].get(label,0.))
            if target_id is not None and target_id not in match['prompt_target_ids']:match['prompt_target_ids'].append(target_id)
    return pool,calls,hits


def _draw(source,targets,all_targets,path,cfg):
    with Image.open(source) as im:full=im.convert('RGB')
    panels=[];size=768;header=40
    try:font=ImageFont.truetype('/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf',16)
    except OSError:font=ImageFont.load_default()
    margin=float(cfg.get('crop_margin',.2))
    for index,t in enumerate(targets,1):
        a,b=t['vlm_bbox_xyxy'],t['sam3_bbox_xyxy']
        union=[min(a[0],b[0]),min(a[1],b[1]),max(a[2],b[2]),max(a[3],b[3])]
        pad=max(4,max(union[2]-union[0],union[3]-union[1])*margin)
        crop=[max(0,math.floor(union[0]-pad)),max(0,math.floor(union[1]-pad)),
              min(full.width,math.ceil(union[2]+pad)),min(full.height,math.ceil(union[3]+pad))]
        im=full.crop(crop);scale=min(size/im.width,(size-header)/im.height)
        im=im.resize((max(1,round(im.width*scale)),max(1,round(im.height*scale))),Image.Resampling.LANCZOS)
        panel=Image.new('RGB',(size,size),'white');ox=(size-im.width)//2;oy=header+(size-header-im.height)//2
        panel.paste(im,(ox,oy));d=ImageDraw.Draw(panel)
        d.text((8,10),f'{index} {t["temp_id"]} {t["label"]}: red VLM / blue SAM3',fill='black',font=font)
        def project(box):return [(box[0]-crop[0])*scale+ox,(box[1]-crop[1])*scale+oy,
                                 (box[2]-crop[0])*scale+ox,(box[3]-crop[1])*scale+oy]
        for other in all_targets:
            if other['temp_id']!=t['temp_id'] and other['label']==t['label'] and iou(other['vlm_bbox_xyxy'],union)>0:
                box=project(other['vlm_bbox_xyxy']);box=[max(0,min(v,size-1)) for v in box]
                if box[2]>box[0] and box[3]>box[1]:d.rectangle(box,outline='#ffd000',width=2)
        d.rectangle(project(a),outline='red',width=3);d.rectangle(project(b),outline='blue',width=3)
        panels.append(panel)
    columns=2 if len(panels)>1 else 1;rows=math.ceil(len(panels)/columns)
    canvas=Image.new('RGB',(size*columns,size*rows),'white')
    for i,panel in enumerate(panels):canvas.paste(panel,((i%columns)*size,(i//columns)*size))
    path.parent.mkdir(parents=True,exist_ok=True);canvas.save(path)


def _verify(arguments):
    targets,entry,source,image,cfg,width,height=arguments
    prompt=json.dumps({'image_roles':['clean_original','numbered_crop_panels'],
        'targets':[{k:v for k,v in t.items() if k not in {'mask_rle','verification'}} for t in targets],
        'original_size':[width,height]},ensure_ascii=False)
    pending={t['temp_id']:t for t in targets};answers={};records=[]
    for attempt in range(1,int(cfg.get('retry_count',1))+2):
        active=list(pending);error=None;response=None
        try:
            response=LLMClient(entry).chat_json(SAM3_VERIFY_SYSTEM,prompt+ '\nOnly return these unresolved IDs: '+json.dumps(active),images=[source,str(image)])
            rows=response.get('results');by_id={};duplicates=set()
            if not isinstance(rows,list):raise ValueError('missing results list')
            for row in rows:
                if not isinstance(row,dict):continue
                tid=row.get('temp_id')
                if tid not in pending:continue
                if tid in by_id:duplicates.add(tid)
                by_id[tid]=row
            for tid in active:
                row=by_id.get(tid)
                if row is None or tid in duplicates:continue
                action=row.get('action');conf=row.get('confidence')
                if isinstance(conf,bool) or not isinstance(conf,(int,float)) or not math.isfinite(conf) or not 0<=conf<=1:continue
                if action not in {'keep_vlm','use_sam3','refine','ambiguous'}:continue
                box=None
                if action=='refine':
                    values=row.get('bbox_1000')
                    if not isinstance(values,list) or len(values)!=4:continue
                    try:box=_box([float(v)*(width if i%2==0 else height)/1000 for i,v in enumerate(values)],width,height)
                    except (ValueError,TypeError):continue
                    if box is None:continue
                answers[tid]={'valid':True,'action':action,'confidence':conf,'reason':str(row.get('reason','')),
                              'refined_bbox_xyxy':box,'attempts':attempt}
                del pending[tid]
        except Exception as exc:error=f'{type(exc).__name__}: {str(exc)[:300]}'
        records.append({'attempt':attempt,'target_ids':active,'raw_response':response,'error':error})
        if not pending:break
    for tid in pending:answers[tid]={'valid':False,'action':'ambiguous','confidence':None,
        'reason':'verification_failed_or_missing_result','attempts':len(records)}
    return answers,records,prompt


def unified_sam3(candidates,results,entry,source,width,height,cfg,run_dir,round_number):
    """Return updated existing/new grounding together; candidate IDs/count never change."""
    started=time.monotonic();directory=run_dir/'02s_sam3'/f'round_{round_number:02d}'
    original={r['temp_id']:dict(r) for r in results};updated={k:dict(v) for k,v in original.items()}
    eligible=[c for c in candidates if _box(original.get(c['temp_id'],{}).get('bbox_xyxy'),width,height)]
    labels=sorted({c['raw_label'].strip().lower() for c in eligible})
    use_boxes=bool(cfg.get('use_box_prompt',False))
    prompts=[(c['raw_label'].strip().lower(),_box(original[c['temp_id']]['bbox_xyxy'],width,height),c['temp_id']) for c in eligible] if use_boxes else None
    pool,sam_calls,cache_hits=_pool(labels,source,cfg,run_dir/'02s_sam3'/'cache',width,height,prompts)
    minimum=float(cfg.get('min_match_iou',.3));weights={}
    for i,c in enumerate(eligible):
        label=c['raw_label'].strip().lower();box=original[c['temp_id']]['bbox_xyxy']
        for j,inst in enumerate(pool):
            if label not in inst['scores_by_label']:continue
            if use_boxes and c['temp_id'] not in inst['prompt_target_ids']:continue
            overlap=iou(box,inst['bbox_xyxy'])
            if overlap>=minimum:weights[i,j]=len(eligible)+1+overlap
    assignment=dict(_assign_one_to_one(len(eligible),len(pool),weights));targets=[];decisions=[]
    for i,c in enumerate(eligible):
        tid=c['temp_id'];label=c['raw_label'].strip().lower();old=original[tid]['bbox_xyxy']
        if i not in assignment:
            updated[tid]['sam3']={'action':'fallback_vlm','reason':'no_eligible_unique_sam3_match','original_bbox_xyxy':old}
            continue
        inst=pool[assignment[i]];overlap=iou(old,inst['bbox_xyxy'])
        alternatives=[iou(old,p['bbox_xyxy']) for j,p in enumerate(pool) if j!=assignment[i] and label in p['scores_by_label']]
        gap=overlap-max(alternatives,default=0)
        verify=overlap<float(cfg.get('verify_below_iou',.7)) or gap<float(cfg.get('ambiguity_margin',.1))
        targets.append({'temp_id':tid,'label':label,'referring_expression':c.get('referring_expression',''),
            'attributes':c.get('attributes',[]),'vlm_bbox_xyxy':old,'sam3_bbox_xyxy':inst['bbox_xyxy'],
            'instance_id':inst['instance_id'],'sam3_score':inst['scores_by_label'][label],
            'prompt_mode':'text_box' if use_boxes else 'text','prompt_bbox_xyxy':old if use_boxes else None,
            'match_iou':overlap,'match_margin':gap,'needs_verification':verify,'mask_rle':inst['mask_rle']})
    uncertain=[t for t in targets if t['needs_verification']];per_call=max(1,min(4,int(cfg.get('panels_per_call',4))))
    groups=[uncertain[i:i+per_call] for i in range(0,len(uncertain),per_call)];arguments=[]
    for i,group in enumerate(groups,1):
        image=directory/'verification_images'/f'batch_{i:04d}.png';_draw(source,group,targets,image,cfg)
        arguments.append((group,entry,source,image,cfg,width,height))
    if arguments:
        with ThreadPoolExecutor(max_workers=min(int(cfg.get('max_workers',12)),len(arguments))) as executor:
            verified=list(executor.map(_verify,arguments))
    else:verified=[]
    answers={};call_records=[]
    for group,(answer,records,prompt) in zip(groups,verified):
        answers.update(answer);call_records.append({'target_ids':[t['temp_id'] for t in group],'prompt':prompt,'requests':records})
    threshold=float(cfg.get('apply_confidence_threshold',.75))
    for t in targets:
        tid=t['temp_id'];v=answers.get(tid);action='use_sam3';final=t['sam3_bbox_xyxy'];mask=t['mask_rle']
        if v:
            action=v['action']
            if not v['valid'] or v['confidence']<threshold or action in {'ambiguous','keep_vlm'}:
                action='fallback_vlm';final=t['vlm_bbox_xyxy'];mask=None
            elif action=='refine':final=v['refined_bbox_xyxy'];mask=None
        record={k:value for k,value in t.items() if k!='mask_rle'}
        record.update(action=action,final_bbox_xyxy=final,verification=v)
        updated[tid]['sam3']=record;updated[tid]['bbox_xyxy']=final
        if action!='fallback_vlm':
            updated[tid].update(status='grounded',failure_reason=None)
            if v:updated[tid]['grounding_confidence']=v['confidence']
        updated[tid].pop('mask_rle',None)
        if mask:updated[tid]['mask_rle']=mask
        decisions.append(record)
    output=[updated[r['temp_id']] for r in results]
    # Record non-matches, including nodes with no original usable box.
    for row in output:
        if 'sam3' not in row:row['sam3']={'action':'fallback_vlm','reason':'no_usable_vlm_box','original_bbox_xyxy':row.get('bbox_xyxy')}
    # A later VLM correction must not create a new collision between distinct same-class boxes.
    collision_reverts=0
    for i,a in enumerate(eligible):
        for b in eligible[i+1:]:
            if a['raw_label'].strip().lower()!=b['raw_label'].strip().lower():continue
            aid,bid=a['temp_id'],b['temp_id']
            if (iou(updated[aid]['bbox_xyxy'],updated[bid]['bbox_xyxy'])>=.8 and
                    iou(original[aid]['bbox_xyxy'],original[bid]['bbox_xyxy'])<.8):
                for tid in [aid,bid]:
                    if updated[tid]['sam3']['action']=='fallback_vlm':continue
                    rejected=updated[tid]['bbox_xyxy']
                    updated[tid]['bbox_xyxy']=original[tid]['bbox_xyxy']
                    updated[tid]['status']=original[tid].get('status','grounded')
                    updated[tid]['grounding_confidence']=original[tid].get('grounding_confidence')
                    updated[tid]['failure_reason']=original[tid].get('failure_reason')
                    updated[tid].pop('mask_rle',None)
                    updated[tid]['sam3'].update(action='fallback_vlm',reason='new_same_class_bbox_collision',
                        rejected_bbox_xyxy=rejected,final_bbox_xyxy=original[tid]['bbox_xyxy'])
                    collision_reverts+=1
    summary={'prompt_mode':'text_box' if use_boxes else 'text','round':round_number,'nodes':len(candidates),'eligible_nodes':len(eligible),'sam3_concept_calls':sam_calls,
        'sam3_cache_hits':cache_hits,'sam3_instances':len(pool),'matched_nodes':len(targets),
        'adopted_sam3':sum(r['sam3']['action']=='use_sam3' for r in output),
        'vlm_refined':sum(r['sam3']['action']=='refine' for r in output),
        'fallback_vlm':sum(r['sam3']['action']=='fallback_vlm' for r in output),
        'verification_nodes':len(uncertain),'verification_api_calls':sum(len(r['requests']) for r in call_records),
        'collision_reverts':collision_reverts,
        'wall_seconds':round(time.monotonic()-started,3)}
    _save(directory/'input_grounding.json',results);_save(directory/'decisions.json',decisions)
    _save(directory/'verification_requests.json',call_records);_save(directory/'output_grounding.json',output)
    _save(directory/'summary.json',summary)
    return output,summary
