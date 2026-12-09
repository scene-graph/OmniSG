"""Box prompts are local SAM3 inputs; tests never contact a VLM."""
import json
import numpy as np
import pytest
from PIL import Image
from omnisg.vision import sam3_backend as backend
from omnisg.operators import image_node_sam3 as image_sam3
from omnisg.operators.video_track import _sam3_seed_mask


def test_backend_processor_box_and_legacy_text(tmp_path,monkeypatch):
    import torch
    source=tmp_path/'image.png';Image.new('RGB',(20,10),'white').save(source)
    captures=[]
    class Batch(dict):
        def to(self,device):return self
    class Processor:
        def __call__(self,**kwargs):captures.append(kwargs);return Batch()
        def post_process_instance_segmentation(self,*args,**kwargs):
            return [{'masks':torch.ones((1,10,20),dtype=torch.bool),'boxes':torch.tensor([[0,0,20,10]]),'scores':torch.tensor([.9])}]
    monkeypatch.setattr(backend,'_require_deps',lambda:None)
    monkeypatch.setattr(backend,'_load',lambda *args:(lambda **kwargs:None,Processor()))
    backend.segment_concept(str(source),'shirt',device='cpu',bbox_xyxy=[-2,1,30,9])
    assert captures[-1]['input_boxes']==[[[0.,1.,20.,9.]]]
    assert captures[-1]['input_boxes_labels']==[[1]] and captures[-1]['text']=='shirt'
    backend.segment_concept(str(source),'shirt',device='cpu')
    assert 'input_boxes' not in captures[-1]
    for box in [[2,2,2,5],[0,0,float('nan'),5],[30,0,40,5],[1,2,3]]:
        with pytest.raises(ValueError):backend.segment_concept(str(source),'shirt',device='cpu',bbox_xyxy=box)


def test_prompt_cache_and_same_label_instances(tmp_path,monkeypatch):
    source=tmp_path/'image.png';Image.new('RGB',(20,10),'white').save(source);calls=[]
    def segment(path,label,**kwargs):
        calls.append(kwargs);b=kwargs.get('bbox_xyxy',[1,1,9,9]);x,y,x1,y1=map(int,b)
        mask=np.zeros((10,20),bool);mask[y:y1,x:x1]=True
        return [{'mask':mask,'box':b,'score':.9}]
    monkeypatch.setattr(backend,'segment_concept',segment)
    cfg={'use_box_prompt':True,'min_match_iou':.3,'verify_below_iou':0.,'ambiguity_margin':0.}
    candidates=[dict(temp_id='a',raw_label='chair'),dict(temp_id='b',raw_label='chair')]
    results=[dict(temp_id='a',bbox_xyxy=[1,1,9,9]),dict(temp_id='b',bbox_xyxy=[11,1,19,9])]
    updated,summary=image_sam3.unified_sam3(candidates,results,None,str(source),20,10,cfg,tmp_path/'run',0)
    assert summary['adopted_sam3']==2 and summary['prompt_mode']=='text_box'
    assert [x['bbox_xyxy'] for x in updated]==[x['bbox_xyxy'] for x in results]
    assert len(calls)==2
    _,summary=image_sam3.unified_sam3(candidates,results,None,str(source),20,10,cfg,tmp_path/'run',1)
    assert len(calls)==2 and summary['sam3_cache_hits']==2
    metadata=[json.loads(p.read_text()) for p in (tmp_path/'run/02s_sam3/cache').glob('*.json')]
    assert {tuple(m['prompt_bbox_xyxy']) for m in metadata}=={(1,1,9,9),(11,1,19,9)}
    # Disabling box prompts uses one concept call, not one call per node.
    image_sam3._pool(['chair'],str(source),{},tmp_path/'text_cache',20,10)
    assert 'bbox_xyxy' not in calls[-1]


def test_same_mask_cannot_be_assigned_twice(tmp_path,monkeypatch):
    source=tmp_path/'image.png';Image.new('RGB',(10,10),'white').save(source)
    mask=np.zeros((10,10),bool);mask[1:9,1:9]=True
    monkeypatch.setattr(backend,'segment_concept',lambda *a,**k:[dict(mask=mask,box=[1,1,9,9],score=.9)])
    cs=[dict(temp_id=i,raw_label='chair') for i in ['a','b']];rs=[dict(temp_id=i,bbox_xyxy=[1,1,9,9]) for i in ['a','b']]
    _,s=image_sam3.unified_sam3(cs,rs,None,str(source),10,10,{'use_box_prompt':True,'verify_below_iou':0.,'ambiguity_margin':0.},tmp_path/'run',0)
    assert s['adopted_sam3']==1 and s['fallback_vlm']==1


def test_video_xywh_conversion_and_matching(monkeypatch):
    captures=[];target=np.ones((10,20),bool);other=np.zeros((10,20),bool)
    def segment(*args,**kwargs):
        captures.append(kwargs)
        return [dict(mask=other,box=[0,0,2,2],score=.99),dict(mask=target,box=[4,3,10,8],score=.8)]
    monkeypatch.setattr(backend,'segment_concept',segment)
    det={'label':'shirt','box':[4,3,6,5]}
    result=_sam3_seed_mask(det,{'path':'unused'}, {'use_box_prompt':True})
    assert captures[-1]['bbox_xyxy']==[4,3,10,8] and result is target
    _sam3_seed_mask(det,{'path':'unused'}, {})
    assert 'bbox_xyxy' not in captures[-1]
