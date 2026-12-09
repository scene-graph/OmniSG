import copy,json
import pytest
from PIL import Image
from omnisg.operators import image_node_first as op
from omnisg.core.schema import SceneGraph,Node,Edge,Meta


def rows(ids,labels=None):
 c=[dict(temp_id=i,name=i,raw_label=(labels or {}).get(i,'chair'),referring_expression=i,
         attributes=[],discovery_confidence=.9,discovery_source='primary') for i in ids]
 r=[dict(temp_id=i,bbox_xyxy=[10,10,90,90],status='grounded',grounding_confidence=.9) for i in ids]
 return c,r

@pytest.fixture
def env(tmp_path,monkeypatch):
 image=tmp_path/'source.png';Image.new('RGB',(120,100),'white').save(image)
 config={'supplemental_discovery':{'duplicate_verification':{'enabled':True,'iou_threshold':.8,'apply_confidence_threshold':.8,'retry_count':0}}}
 state={'action':'delete','responses':[]}
 def chat(self,system,user,images=None,**kw):
  assert system==op.DUPLICATE_VERIFICATION_SYSTEM
  task=json.loads(user)
  if state['action']=='invalid':return {'unexpected':True}
  results=[]
  for panel in task['panels']:
   state['responses'].append(panel)
   results.append(dict(pair_id=panel['pair_id'],target_temp_id=panel['target']['temp_id'],
    action=state['action'],duplicate_of=panel['reference']['temp_id'] if state['action']=='delete' else None,
    confidence=.99,reason='controlled offline verifier'))
  return {'results':results}
 monkeypatch.setattr(op.LLMClient,'chat_json',chat)
 def run(c,r,round_id=1,mode='intra_round',history=None,history_results=None):
  return op.deduplicate_nodes(c,r,reference_nodes=history,reference_results=history_results,round_id=round_id,
   mode=mode,entry={'provider':'mock','model_id':'mock'},source_file=str(image),width=120,height=100,settings=config,run_dir=tmp_path/'run')
 return run,state,tmp_path

def test_round1_no_duplicates(env):
 run,_,_=env;c,r=rows(['a','b']);r[1]['bbox_xyxy']=[95,10,110,90]
 k,_,a=run(c,r);assert len(k)==2 and a['candidate_pairs']==0

def test_round1_duplicates_deterministic(env):
 run,_,_=env;c,r=rows(['c','a','b']);k,_,a=run(c,r)
 k2,_,_=run(list(reversed(c)),list(reversed(r)))
 assert [x['temp_id'] for x in k]==[x['temp_id'] for x in k2]==['a']
 assert all(x['duplicate_of']=='a' for x in a['audit'] if x['dedup_status']=='deleted')

def test_round2_internal(env):
 run,_,_=env;c,r=rows(['r2_a','r2_b']);k,_,a=run(c,r,2);assert len(k)==1 and a['removed_nodes']==1

def test_cross_history_unchanged(env):
 run,_,_=env;h,hr=rows(['old']);c,r=rows(['new']);before=copy.deepcopy((h,hr));k,_,a=run(c,r,2,'cross_round',h,hr)
 assert not k and a['audit'][0]['duplicate_of']=='old' and (h,hr)==before

def test_both_intra_and_cross(env):
 run,_,_=env;h,hr=rows(['old']);c,r=rows(['a','b']);k,kr,a=run(c,r,2);k,_,b=run(k,kr,2,'cross_round',h,hr)
 assert not k and a['removed_nodes']==b['removed_nodes']==1

def test_cross_does_not_compare_new_to_new(env):
 run,_,_=env;c,r=rows(['a','b']);k,_,a=run(c,r,2,'cross_round',[],[]);assert len(k)==2 and a['candidate_pairs']==0

def test_different_labels_are_checked(env):
 run,state,_=env;c,r=rows(['a','b'],{'a':'chair','b':'sofa'});k,_,a=run(c,r);assert a['candidate_pairs']==1 and len(k)==1

def test_same_label_distinct_objects_keep(env):
 run,state,_=env;state['action']='keep';c,r=rows(['a','b']);k,_,_=run(c,r);assert len(k)==2

def test_empty(env):
 run,_,_=env;k,kr,a=run([],[]);assert k==kr==[] and a['candidate_pairs']==0

def test_invalid_vlm_keeps(env):
 run,state,_=env;state['action']='invalid';c,r=rows(['a','b']);k,_,a=run(c,r);assert len(k)==2 and not a['checks'][0]['valid']

def test_four_rounds(env):
 run,state,_=env;state['action']='keep';history=[];localized=[]
 for rid in range(1,5):
  c,r=rows([f'r{rid}_a',f'r{rid}_b']);c,r,_=run(c,r,rid)
  c,r,_=run(c,r,rid,'cross_round',history,localized);history+=c;localized+=r
 assert len(history)==len({c['temp_id'] for c in history})==8

def test_id_collision_rejected(env):
 run,_,_=env;c,r=rows(['a']);
 with pytest.raises(ValueError):run(c,r,2,'cross_round',c,r)

def test_ungrounded_not_deleted(env):
 run,_,_=env;c,r=rows(['a']);r[0]['bbox_xyxy']=None;r[0]['status']='ungrounded';k,_,_=run(c,r);assert len(k)==1

def test_schema_and_relation_references(env):
 run,_,_=env;c,r=rows(['a','b','c']);r[2]['bbox_xyxy']=[95,10,110,90];c,r,_=run(c,r)
 nodes=[Node(id=f'n{i:03d}',label=x['raw_label']) for i,x in enumerate(c,1)]
 graph=SceneGraph(meta=Meta(modality='image',model='mock'),nodes=nodes,edges=[Edge(id='e1',subject=nodes[0].id,object=nodes[1].id,predicate='near')])
 reread=SceneGraph.model_validate_json(graph.model_dump_json());assert all(e.subject in {n.id for n in reread.nodes} and e.object in {n.id for n in reread.nodes} for e in reread.edges)

def test_round_artifacts(env):
 run,_,path=env;c,r=rows(['a','b']);run(c,r);p=path/'run/dedup_rounds/round_01';assert (p/'intra_round.csv').exists() and (p/'intra_round_retained.json').exists()

@pytest.mark.parametrize("sam3_enabled", [False, True])
def test_real_orchestrator_four_rounds(tmp_path,monkeypatch,sam3_enabled):
 from omnisg.core.context import PipelineContext
 image=tmp_path/'image.png';Image.new('RGB',(640,480),'white').save(image)
 ctx=PipelineContext(modality='image',source_file=str(image),model='mock',config={'image':{'node_first':{'run_dir':str(tmp_path/'pipeline'),'grounding_refinement':{'enabled':False},'supplemental_discovery':{'enabled':True,'max_rounds':3,'tile_discovery':{'enabled':False},'share_first_round_history':False,'duplicate_verification':{'enabled':False}}}}})
 ctx.config['image']['node_first']['sam3_grounding']={'enabled':sam3_enabled}
 sam_calls=[]
 def sam(c,r,entry,source,w,h,cfg,folder,round_number):
  sam_calls.append((round_number,len(c)))
  assert (folder/'dedup_rounds/round_01/intra_round.json').exists()
  return copy.deepcopy(r),{'verification_api_calls':0}
 monkeypatch.setattr(op,'unified_sam3',sam)
 op.node_first_discovery(ctx);op.node_first_grounding(ctx)
 def discover(args):
  rid=json.loads(args[1])['round']
  return {'attempts':1,'error':None,'response':{'new_nodes':[{'name':f'extra{rid}','label':f'object{rid}','referring_expression':f'object {rid}','attributes':[],'confidence':.9}]}}
 def grounding(candidates,*args):return ([dict(temp_id=c['temp_id'],bbox_xyxy=[100,100,150,150],status='grounded',grounding_confidence=.9) for c in candidates],0)
 monkeypatch.setattr(op,'_supplemental_discovery_call',discover)
 monkeypatch.setattr(op,'_ground_supplemental_candidates',grounding)
 monkeypatch.setattr(op,'_refine_supplemental_candidates',lambda ctx,rid,c,r,*a,**kw:(r,0))
 op.node_first_supplemental_discovery(ctx);op.node_first_reconciliation(ctx)
 summary=json.loads((tmp_path/'pipeline/dedup_rounds/summary.json').read_text())
 assert len(summary)==4 and [x['round_id'] for x in summary]==[1,2,3,4]
 assert [x['total_retained'] for x in summary]==[4,5,6,7]
 assert len(ctx.state['reconciled_nodes']['nodes'])==7
 assert [rid for rid,_ in sam_calls]==([1,2,3] if sam3_enabled else [])
 assert (tmp_path/'pipeline/dedup_rounds/summary.csv').exists()
