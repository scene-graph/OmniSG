import json
from unittest.mock import patch
from omnisg.operators.image_relation_batch import predict_batch


def test_optional_fixed_vocabulary_and_none():
    batch={'batch_id':'b','path':'unused.png','allowed_predicates':['none','inside'],
        'tasks':[{'task_id':'p','node_a':'n0','node_b':'n1','max_retries':0}],
        'panels':[{'pair_id':'p','panel_id':1}]}
    def reply(self,system,user,images):
        assert json.loads(user)['allowed_predicates']==['none','inside']
        return {'results':[{'pair_id':'p','relations':[
            {'subject':'A','object':'B','predicate':'none','confidence':.8}]}]}
    with patch('omnisg.operators.image_relation_batch.LLMClient.chat_json',reply):
        result=predict_batch((batch,{'name':'mock','provider':'mock'},False,{}))
    assert result['results'][0]['status']=='completed_negative'


def test_fixed_vocabulary_rejects_out_of_list():
    batch={'batch_id':'b','path':'unused.png','allowed_predicates':['inside'],
        'tasks':[{'task_id':'p','node_a':'n0','node_b':'n1','max_retries':0}],
        'panels':[{'pair_id':'p','panel_id':1}]}
    reply={'results':[{'pair_id':'p','relations':[
        {'subject':'A','object':'B','predicate':'near','confidence':.8}]}]}
    with patch('omnisg.operators.image_relation_batch.LLMClient.chat_json',return_value=reply):
        result=predict_batch((batch,{'name':'mock','provider':'mock'},False,{}))
    assert result['results'][0]['status']=='failed'
