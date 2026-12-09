import numpy as np
from unittest.mock import patch
from omnisg.operators.pc_node_first import _split_candidate


def test_disabled_keeps_one_mask_as_one_candidate():
    points=np.array([[0.,0.,0.],[10.,0.,0.],[20.,0.,0.]])
    indices=np.array([0,1,2])
    with patch('omnisg.vision.pointcloud.cluster_dbscan',side_effect=AssertionError('must not cluster')):
        result=_split_candidate(indices,'towel',{'points':points},
             {'backprojection':{'split_disconnected_components':False}})
    assert len(result)==1
    np.testing.assert_array_equal(result[0],indices)
