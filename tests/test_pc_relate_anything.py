import numpy as np
from omnisg.operators.pc_relate_anything import projected_pair_nodes
from omnisg.operators.image_relate_anything import predicates_from_config


def test_projection_boxes_and_missing_target():
    index=np.array([[0,0,-1],[1,2,2]])
    owner=np.array([4,4,7])
    nodes=projected_pair_nodes(index,owner,4,7)
    assert nodes[0]['grounding']['bbox']==[0,0,2,2]
    assert nodes[1]['grounding']['bbox']==[1,1,2,1]
    assert projected_pair_nodes(index,owner,4,9) is None


def test_fixed_dataset_relation_vocabulary():
    labels=predicates_from_config({'vocabulary_path':'configs/dssg_predicates.json'})
    assert len(labels)==27 and 'supported by' in labels and labels[0]=='none'
