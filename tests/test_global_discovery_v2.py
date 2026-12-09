"""Quality objective checks, independent of learned models and GT labels."""
import numpy as np
import pytest
pytest.importorskip('open3d')
from omnisg.vision.global_discovery_views import surface_quality, greedy_quality, select_global_views
from test_global_discovery_views import room


def sample():
    return {'points':np.array([[0.,0,0]]),'normals':np.array([[0.,0,1]])}


def pose(x,z):
    return {'pos':np.array([x,0.,z]),'target':np.array([0.,0,0])}


def test_resolution_and_angle():
    s=sample();idx=np.array([0])
    near=surface_quality(s,idx,pose(0,1));far=surface_quality(s,idx,pose(0,10))
    grazing=surface_quality(s,idx,pose(1,.01))
    assert near['quality'][0]>far['quality'][0]
    assert near['quality'][0]>grazing['quality'][0]
    assert np.isclose(near['pixels_per_square_meter'][0]/far['pixels_per_square_meter'][0],100)
    assert near['quality'][0]<=1


def test_fov_and_resolution_change_density():
    a=surface_quality(sample(),np.array([0]),pose(0,2),width=768)
    b=surface_quality(sample(),np.array([0]),pose(0,2),width=384)
    c=surface_quality(sample(),np.array([0]),pose(0,2),width=768,fov=90)
    assert np.isclose(a['pixels_per_square_meter'][0]/b['pixels_per_square_meter'][0],4)
    assert c['pixels_per_square_meter'][0]<a['pixels_per_square_meter'][0]


def test_normal_fallback_and_oriented_mode():
    s=sample();flip={**s,'normals':-s['normals']};idx=np.array([0])
    a=surface_quality(s,idx,pose(0,1))['quality']
    assert np.array_equal(a,surface_quality(flip,idx,pose(0,1))['quality'])
    assert surface_quality(flip,idx,pose(0,1),cfg={'normal_mode':'oriented'})['quality'][0]==0


def test_sparse_best_quality_gain_not_repeated_sum():
    rows=[(np.array([0,1]),np.array([.8,.1])),(np.array([0,1]),np.array([.7,.7])),
          (np.array([0,1]),np.array([.7,.7]))]
    selected,gains,total=greedy_quality(rows,2,4)
    assert selected==[1,0]
    assert np.allclose(gains,[.7,.05]) and np.isclose(total,.75)


def test_weighted_area_and_no_quality():
    rows=[(np.array([0]),np.array([1.])),(np.array([1]),np.array([.5]))]
    chosen,_,value=greedy_quality(rows,2,1,weights=np.array([1.,3.]))
    assert chosen==[1] and np.isclose(value,.375)
    assert greedy_quality([],2)==([],[],0.)
    assert greedy_quality([(np.array([0]),np.array([0.]))],2)==([],[],0.)


def test_threshold_validation():
    with pytest.raises(ValueError):
        surface_quality(sample(),np.array([0]),pose(0,1),cfg={'min_pixels_per_square_meter':10,'target_pixels_per_square_meter':10})


def test_v1_v2_same_candidates_and_v2_deterministic():
    v,f=room();cfg={'grid_spacing_m':1,'max_candidates':24,'surface_samples':1500,'random_seed':42}
    a,ra,sa=select_global_views(v,f,{**cfg,'method':'visibility_aware'})
    b,rb,sb=select_global_views(v,f,{**cfg,'method':'quality_aware'})
    c,rc,_=select_global_views(v,f,{**cfg,'method':'quality_aware'})
    assert len(a)==len(b)==len(c)==4
    assert [(r['pos'],r['target']) for r in ra['candidates']]==[(r['pos'],r['target']) for r in rb['candidates']]
    assert np.array_equal(sa['points'],sb['points'])
    assert [r['pos'].tolist() for r in b]==[r['pos'].tolist() for r in c]
    assert rb['objective']=='quality_weighted_coverage'
    assert np.isclose(sum(rb['marginal_gains']),rb['objective_value'])
    assert 0<=rb['surface_coverage']<=1 and 0<=rb['objective_value']<=1
    assert len(set(p['name'] for p in b))==4


def test_v2_no_free_space_does_not_relax_safety():
    v,f=room();poses,report,_=select_global_views(v,f,{'method':'quality_aware','surface_samples':100,'min_surface_clearance_m':10})
    assert poses==[] and report['status']=='insufficient_valid_views'
