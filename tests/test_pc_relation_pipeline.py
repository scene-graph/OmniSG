from types import SimpleNamespace
from unittest.mock import patch
import json
import numpy as np
from PIL import Image
from omnisg.operators.pc_graph import pc_relations,pc_build_graph


def test_integrated_relations_and_graph(tmp_path):
    pts=np.array([[0,0,0],[1,1,1]],np.float32)
    nodes=[{'label':f'object{i}','point_idx':np.array([0,1])} for i in range(5)]
    image=tmp_path/'image.png';Image.new('RGB',(80,80)).save(image)
    ctx=SimpleNamespace(config={'pointcloud':{'relationship_prediction':{'method':'physical_view_vlm','score_threshold':.5,'pairs_per_batch':6}}},
        model='mock',modality='pointcloud',source_file='test.ply',steps=[],
        state={'pc':{'points':pts,'colors':None},'instances':nodes,'pc_dir':str(tmp_path)})
    def crop(ctx,a,b): return None if (a,b)==(0,1) else str(image)
    def reply(self,system,prompt,images):
        req=json.loads(prompt)
        return {'results':[{'pair_id':r['pair_id'],'relations':[{'subject':'A','object':'B','predicate':'near','confidence':.8}]} for r in req['pairs']]}
    with patch('omnisg.operators.pc_graph._pair_crop',crop),patch('omnisg.operators.image_relation_batch.LLMClient.chat_json',reply):
        pc_relations(ctx)
    summary=ctx.state['_last_output']
    assert summary['selected_pairs']==10 and summary['pairs_with_views']==9
    assert summary['no_valid_view_pairs']==1 and summary['batch_count']==2
    assert summary['vlm_api_calls']==2 and summary['vlm_failed_pairs']==0
    assert sum(e['source']=='vlm' for e in ctx.state['pc_edges'])==9
    assert all(tuple(sorted((e['subject'],e['object'])))==(0,1) for e in ctx.state['pc_edges'] if e['source']=='geometric_fallback')
    pc_build_graph(ctx)
    assert len(ctx.graph.nodes)==5 and len(ctx.graph.edges)==summary['total_edges']


def test_no_candidates_no_vlm(tmp_path):
    ctx=SimpleNamespace(config={'pointcloud':{'relationship_prediction':{'method':'physical_view_vlm'}}},state={
        'instances':[{'label':'one','point_idx':np.array([0])}],
        'pc':{'points':np.zeros((1,3))},'pc_dir':str(tmp_path)})
    with patch('omnisg.llm.resolve_model',side_effect=AssertionError('must not call VLM')):
        pc_relations(ctx)
    assert ctx.state['pc_edges']==[]


def test_top_k_per_node_limits_vlm_pairs(tmp_path):
    """top_k_per_node keeps each node's best neighbours (union of both endpoints), so far
    fewer than all 10 pairs of 5 identical nodes are sent to the VLM."""
    pts=np.array([[0,0,0],[1,1,1]],np.float32)
    nodes=[{'label':f'object{i}','point_idx':np.array([0,1])} for i in range(5)]
    image=tmp_path/'image.png';Image.new('RGB',(80,80)).save(image)
    ctx=SimpleNamespace(config={'pointcloud':{'relationship_prediction':{'method':'physical_view_vlm','score_threshold':.5,'pairs_per_batch':6,'top_k_per_node':1}}},
        model='mock',modality='pointcloud',source_file='test.ply',steps=[],
        state={'pc':{'points':pts,'colors':None},'instances':nodes,'pc_dir':str(tmp_path)})
    def crop(ctx,a,b): return str(image)
    def reply(self,system,prompt,images):
        req=json.loads(prompt)
        return {'results':[{'pair_id':r['pair_id'],'relations':[]} for r in req['pairs']]}
    with patch('omnisg.operators.pc_graph._pair_crop',crop),patch('omnisg.operators.image_relation_batch.LLMClient.chat_json',reply):
        pc_relations(ctx)
    summary=ctx.state['_last_output']
    assert 3<=summary['selected_pairs']<10        # each of 5 nodes keeps one pair; endpoints may share
    assert summary['pairs_with_views']==summary['selected_pairs']
