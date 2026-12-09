"""RelateAnything (Maelic, 2026) adapter for existing node-first pair proposals.

Model code/revision is installed separately. Object labels are never model inputs.
The proposed pair sampler retains learned relatedness logits without re-pruning pairs.
"""
from __future__ import annotations
import hashlib
import json
import math
import threading
import time
import types
from pathlib import Path
from PIL import Image

_LOCK=threading.Lock()
_STATE={}
ADAPTER_VERSION='1'

def predicates_from_config(cfg):
    path=Path(cfg.get('vocabulary_path','configs/gqa200_objects.json')).expanduser()
    if not path.is_absolute():path=Path(__file__).resolve().parents[2]/path
    data=json.loads(path.read_text());names=data.get('predicates') if isinstance(data,dict) else None
    if not isinstance(names,list) or not names or any(not isinstance(s,str) or not s.strip() for s in names):
        raise ValueError('RelateAnything requires a nonempty predicates vocabulary, such as gqa200_vocab.json')
    names=[s.strip().lower() for s in names]
    if len(set(names))!=len(names):raise ValueError('duplicate predicates in RelateAnything vocabulary')
    return names


def _get_model(cfg):
    try:
        from relsgg import RelateAnything
    except ImportError as exc:
        raise RuntimeError('RelateAnything backend requires its Python >=3.12 runtime; use .venv-relate-anything/bin/python') from exc
    names=predicates_from_config(cfg)
    checkpoint=Path(cfg['checkpoint']).resolve()
    signature=(str(checkpoint),cfg.get('device','cuda'),tuple(names))
    if _STATE.get('signature')!=signature:
        from relsgg.api import load_sidecar_embeddings
        model=RelateAnything.from_checkpoint(str(checkpoint),predicates=names,device=cfg.get('device','cuda'),
            embeddings=load_sidecar_embeddings(str(checkpoint),names))
        _STATE.clear();_STATE.update(signature=signature,model=model)
    return _STATE['model'],names


def _selected_sampler_forward(sampler,boxes,obj_feats,box_counts=None,targets=None,entity_labels=None):
    """Score exactly the requested directed pairs, using the pretrained pair head."""
    import torch
    if targets is not None:raise ValueError('RelateAnything adapter is inference-only')
    pairs=sampler._omnisg_pairs.to(boxes.device)
    sub_idx=pairs[:,0].unsqueeze(0);obj_idx=pairs[:,1].unsqueeze(0)
    if boxes.shape[0]!=1:raise ValueError('adapter expects batch size 1')
    zs,zo=sampler.f_sub(obj_feats),sampler.f_obj(obj_feats)
    rel_logits=(zs[:,pairs[:,0]]*zo[:,pairs[:,1]]).sum(-1)/(sampler.rel_dim**.5)
    valid=torch.ones_like(sub_idx,dtype=torch.bool)
    labels=torch.full_like(sub_idx,-1)
    zero=boxes.new_zeros(())
    return sub_idx,obj_idx,valid,labels,zero,zero,rel_logits


def predict_relations(source_file,node_rows,proposals,cfg):
    import numpy as np
    valid=[]
    for node in node_rows:
        box=(node.get('grounding') or {}).get('bbox')
        if box and len(box)==4 and all(math.isfinite(float(x)) for x in box) and box[2]>0 and box[3]>0:
            valid.append(node)
    index={node['id']:i for i,node in enumerate(valid)}
    selected=[p for p in proposals if p.get('selected') and p['node_a'] in index and p['node_b'] in index]
    results=[];task_map={frozenset([p['node_a'],p['node_b']]):p for p in selected}
    if not selected:
        for p in proposals:results.append({'task_id':p['pair_id'],'status':'skipped','relations':[],
            'attempts':0,'latency_seconds':0,'model':'RelateAnything','error':'pair_pruned_or_no_usable_boxes'})
        return results,{'backend':'relate_anything','model_api_call_count':0,'model_forward_count':0,'selected_pairs':0}
    boxes=np.array([[n['grounding']['bbox'][0],n['grounding']['bbox'][1],
                     n['grounding']['bbox'][0]+n['grounding']['bbox'][2],
                     n['grounding']['bbox'][1]+n['grounding']['bbox'][3]] for n in valid],dtype=np.float32)
    directed=[]
    for p in selected:
        a,b=index[p['node_a']],index[p['node_b']];directed.extend([(a,b),(b,a)])
    started=time.monotonic()
    # Resident model is shared by image workers; protect both sampler state and GPU memory.
    with _LOCK:
        import torch
        model,names=_get_model(cfg)
        sampler=model.model.sampler
        original_forward=sampler.forward
        sampler._omnisg_pairs=torch.tensor(directed,dtype=torch.long)
        sampler.forward=types.MethodType(_selected_sampler_forward,sampler)
        try:
            with Image.open(source_file) as image:
                triplets=model.predict(image.convert('RGB'),boxes,topk=len(directed),max_boxes=len(valid))
        finally:
            sampler.forward=original_forward
            del sampler._omnisg_pairs
    elapsed=time.monotonic()-started
    relations_by_pair={key:[] for key in task_map};scores=[]
    seen=set()
    for t in triplets:
        si,oi=int(t.subject_idx),int(t.object_idx)
        if not 0<=si<len(valid) or not 0<=oi<len(valid) or si==oi:raise ValueError('RelateAnything returned invalid object indices')
        sid,oid=valid[si]['id'],valid[oi]['id'];key=frozenset([sid,oid])
        if key not in task_map:raise ValueError('RelateAnything returned a pair outside the proposal set')
        pred=str(t.predicate);score=float(t.score)
        if pred not in names or not math.isfinite(score) or not 0<=score<=1:raise ValueError('invalid RelateAnything predicate/score')
        if (sid,oid) in seen:raise ValueError('RelateAnything returned duplicate directed pair')
        seen.add((sid,oid));scores.append(score)
        relations_by_pair[key].append({'subject':sid,'predicate_raw':pred,'object':oid,'edge_confidence':score})
    if len(seen)!=len(directed):raise ValueError(f'RelateAnything omitted directed pairs: {len(seen)}/{len(directed)}')
    for p in proposals:
        rels=relations_by_pair.get(frozenset([p['node_a'],p['node_b']]),[])
        active=p in selected
        results.append({'task_id':p['pair_id'],'status':'completed_positive' if active else 'skipped',
            'relations':rels if active else [],'attempts':0,'latency_seconds':elapsed if active else 0,
            'model':'RelateAnything','provider':'local','error':None if active else 'pair_pruned_or_no_usable_boxes'})
    stats={'backend':'relate_anything','model_api_call_count':0,'model_forward_count':1,
        'selected_pairs':len(selected),'directed_pairs':len(directed),'predicate_count':len(names),
        'node_count':len(valid),'pair_sampler':'existing_proposals_with_pretrained_relatedness',
        'score_contract':'RelateAnything checkpoint calibration; no detection confidence multiplication',
        'bbox_format':'original-image xyxy','mask_input':False,'object_labels_input':False,
        'checkpoint':str(Path(cfg['checkpoint']).resolve()),'adapter_version':ADAPTER_VERSION,
        'wall_seconds':round(elapsed,4),'vocabulary_sha256':hashlib.sha256(json.dumps(names).encode()).hexdigest()}
    return sorted(results,key=lambda r:r['task_id']),stats
