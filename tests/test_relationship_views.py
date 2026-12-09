import numpy as np
import pytest
pytest.importorskip('open3d')
import open3d as o3d
from omnisg.vision.relationship_views import (ray_scene, rays_for_pose, free_space_reason,
    frustum_coverage, mask_metrics, diverse_top_k, generate_candidates, PairViewSelector)


def cube(origin=(0,0,0)):
    m=o3d.geometry.TriangleMesh.create_box(); m.translate(origin)
    return np.asarray(m.vertices),np.asarray(m.triangles)


def test_camera_inside_geometry():
    v,f=cube(); s=ray_scene(v,f)
    assert free_space_reason(np.array([.5,.5,.5]),s,([-2]*3,[3]*3),[s],.15)=='inside_closed_geometry'


def test_clearance():
    v,f=cube(); s=ray_scene(v,f)
    assert free_space_reason(np.array([-.05,.5,.5]),s,([-2]*3,[3]*3),[],.15)=='insufficient_clearance'


def test_outside_frustum():
    pose={'pos':np.array([0,0,0]),'target':np.array([0,1,0])}
    assert frustum_coverage(np.array([[10,1,0],[12,1,0]]),pose,100,100,60)==0


def test_partial_clipping():
    pose={'pos':np.array([0,0,0]),'target':np.array([0,1,0])}
    assert frustum_coverage(np.array([[0,1,0],[10,1,0]]),pose,100,100,60)==.5


def test_occluded():
    ref=np.ones((40,40),bool)
    assert mask_metrics([ref,np.zeros_like(ref)],[ref,ref],{})[1]=='insufficient_visibility'


def test_visible():
    ref=np.ones((40,40),bool)
    m,e=mask_metrics([ref,ref],[ref,ref],{})
    assert e is None and m['visibility']==[1,1] and 0<=m['score']<=1


def test_small_projection():
    mask=np.zeros((40,40),bool); mask[:2,:2]=True
    assert mask_metrics([mask,mask],[mask,mask],{})[1]=='small_projected_object'


def rows():
    return [{'name':str(i),'pos':[1,i*.001,0],'target':[0,0,0],'score':1-i*.1} for i in range(3)]


def test_diversity():
    assert len(diverse_top_k(rows(),{'top_k':3}))==1


def test_no_valid_views():
    v,f=cube(); s=PairViewSelector(v,f,{'min_clearance_m':100,'num_candidates':4})
    chosen,report=s.select(np.array([0,1,2,3]),np.array([4,5,6,7]))
    assert chosen==[] and report.get('limitation')


def test_fewer_than_k():
    assert len(diverse_top_k(rows()[:1],{'top_k':3}))==1


def test_deterministic():
    v,_=cube(); cfg={'seed':42}
    a=generate_candidates(v,v+1,cfg); b=generate_candidates(v,v+1,cfg)
    assert len(a)==72
    assert all(np.array_equal(x['pos'],y['pos']) for x,y in zip(a,b))


def test_renderer_pose_compatibility():
    from omnisg.vision.textured_renderer import TexturedMesh,render_textured_mesh_view
    from pathlib import Path
    v,f=cube(); pose={'pos':np.array([.5,-3,.5]),'target':np.array([.5,.5,.5])}
    mesh=TexturedMesh(Path('synthetic.obj'),v,f,np.zeros((len(f),3,2),np.float32),np.zeros(len(f),np.int32),(np.full((2,2,3),128,np.uint8),))
    rgb,idx,depth,face=render_textured_mesh_view(mesh,f,pose['pos'],pose['target'],width=64,height=64)
    hit=ray_scene(v,f).cast_rays(rays_for_pose(pose,64,64,60))['t_hit'].numpy()
    assert rgb.shape==(64,64,3) and (idx>=0).any()
    assert np.array_equal(np.isfinite(depth),np.isfinite(hit))
    assert np.allclose(depth[np.isfinite(depth)],hit[np.isfinite(hit)])


def test_real_raycast_complete_occlusion():
    # A front box completely hides a smaller rear target from this camera.
    v1,f1=cube((0,0,0)); v2,f2=cube((0,2,0))
    vertices=np.concatenate([v1,v2]); faces=np.concatenate([f1,f2+len(v1)])
    pose={'pos':np.array([.5,-3,.5]),'target':np.array([.5,2.5,.5])}
    rays=rays_for_pose(pose,100,100,60)
    full=ray_scene(vertices,faces).cast_rays(rays)['t_hit'].numpy()
    rear=ray_scene(v2,f2).cast_rays(rays)['t_hit'].numpy()
    mask=np.isfinite(rear)
    visible=mask & np.isclose(rear,full,atol=.001,rtol=.0001)
    assert mask.sum()>0 and visible.sum()==0


def test_original_pair_crop_still_works(tmp_path):
    from types import SimpleNamespace
    from PIL import Image
    from omnisg.operators.pc_graph import _pair_crop
    path=tmp_path/'source.png'; Image.new('RGB',(100,100)).save(path)
    idx=np.full((100,100),-1); idx[10:30,10:30]=0; idx[40:70,40:70]=1
    ctx=SimpleNamespace(config={},state={'pc_dir':str(tmp_path),
        'instances':[{'label':'a'},{'label':'b'}], 'instance_of_point':np.array([0,1]),
        'views':[{'path':str(path),'index_map':idx}]})
    assert _pair_crop(ctx,0,1)==str(tmp_path/'pair_0_1.jpg')
