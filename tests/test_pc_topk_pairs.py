import pytest
from omnisg.vision.pc_pair_scoring import select_instance_pairs


def test_threshold_and_endpoint_union():
    pairs=[{'pair_id':p,'node_a':a,'node_b':b,'score':s}
           for p,a,b,s in [('ab','a','b',.9),('ac','a','c',.8),('bc','b','c',.7),('ad','a','d',.49)]]
    scores={'pairs':pairs}
    select_instance_pairs(scores,.5,1)
    assert {r['pair_id'] for r in pairs if r['selected']}=={'ab','ac'}
    assert scores['threshold_qualified_pairs']==3


def test_no_topk_keeps_thresholded_pairs_and_ties_are_deterministic():
    rows=[{'pair_id':p,'node_a':'a','node_b':b,'score':.5}
          for p,b in [('az','z'),('ab','b')]]
    scores={'pairs':rows}
    select_instance_pairs(scores,.5,None)
    assert scores['selected_pairs']==2
    select_instance_pairs(scores,.5,1)
    assert rows[1]['selected_by_nodes']==['a','b']
    with pytest.raises(ValueError):
        select_instance_pairs(scores,.5,0)
