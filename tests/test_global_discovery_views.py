"""Geometry-only global discovery V1 checks; no GT, SAM3 or VLM."""
import numpy as np
import pytest
pytest.importorskip('open3d')
import open3d as o3d
from omnisg.vision.global_discovery_views import (
    GeometrySpace, candidate_poses, sample_surface, visible_surface,
    greedy_coverage, select_global_views, _scene, camera_rays)


def box(size, origin):
    m=o3d.geometry.TriangleMesh.create_box(*size);m.translate(origin)
    return m


def room(furniture=False, apron=False):
    m=box((8,8,.1),(-2,-2,0)) if apron else box((4,4,.1),(0,0,0))
    for size,origin in [((.1,4,3),(0,0,.1)),((.1,4,3),(3.9,0,.1)),
                        ((4,.1,3),(0,0,.1)),((4,.1,3),(0,3.9,.1))]:
        m+=box(size,origin)
    if furniture: m+=box((1,1,1),(1.5,1.5,.1))
    return np.asarray(m.vertices),np.asarray(m.triangles)


def test_inside_wall_and_clearance():
    s=GeometrySpace(*room(),{})
    assert s.check([.05,2,1.2])['reason']=='insufficient_clearance'
    assert s.check([.2,2,1.2])['reason']=='insufficient_clearance'


def test_inside_closed_furniture():
    s=GeometrySpace(*room(True),{})
    assert s.check([2,2,.6])['reason']=='inside_closed_solid'


def test_outside_room_not_just_aabb():
    s=GeometrySpace(*room(apron=True),{})
    r=s.check([-1,2,1.2])
    assert not r['valid'] and r['space_status']=='unknown'


def test_open_mesh_has_estimated_not_certified_space():
    s=GeometrySpace(*room(),{})
    r=s.check([1,1,1.3])
    assert r['valid'] and r['space_status']=='estimated_interior'


def test_no_reliable_floor():
    v=np.array([[0,0,0],[0,4,0],[0,4,3],[0,0,3]],float)
    s=GeometrySpace(v,np.array([[0,1,2],[0,2,3]]),{})
    assert not s.positions()[0]
    assert s.check([0,2,1])['valid'] is False


def test_floor_path_blocked_by_furniture():
    s=GeometrySpace(*room(True),{})
    assert s.check([2,2,1.8])['reason']=='floor_path_blocked'


def test_blank_direction():
    v,f=room();s=_scene(v,f);samples=sample_surface(v,f,1000)
    pose={'pos':np.array([2,2,4]),'target':np.array([2,2,5])}
    assert not len(visible_surface(s,samples,pose))


def test_wall_direction_visible():
    v,f=room();s=_scene(v,f);samples=sample_surface(v,f,2000)
    pose={'pos':np.array([2,2,1.5]),'target':np.array([3,2,1.5])}
    assert len(visible_surface(s,samples,pose))>0
    depth=s.cast_rays(camera_rays(pose,64,64,60))['t_hit'].numpy()
    assert np.isfinite(depth).mean()>.9


def test_occluded_surface():
    m=box((1,1,1),(0,0,0));s=_scene(np.asarray(m.vertices),np.asarray(m.triangles))
    samples={'points':np.array([[.5,.5,0],[.5,.5,1]]),'normals':np.array([[0,0,-1],[0,0,1]])}
    pose={'pos':np.array([.5,.5,3]),'target':np.array([.5,.5,0])}
    assert visible_surface(s,samples,pose).tolist()==[1]


def test_near_far_projection_and_grazing():
    # Frustum is evaluated on surface points, not triangle counts/centroids.
    v,f=room();s=_scene(v,f);samples=sample_surface(v,f,1000)
    near={'pos':np.array([2,2,1.2]),'target':np.array([3,2,1.2])}
    far={'pos':np.array([-10,2,1.2]),'target':np.array([3,2,1.2])}
    assert set(visible_surface(s,samples,near))!=set(visible_surface(s,samples,far))
    point={'points':np.array([[.1,2,1.2]]),'normals':np.array([[0,1,0]])}
    assert not len(visible_surface(s,point,near))  # tangent normal


def test_y_up_positions():
    v,f=room();v=v[:,[0,2,1]]
    s=GeometrySpace(v,f,{'up_axis':'y','grid_spacing_m':1})
    poses,records=s.positions()
    assert poses and all(np.isclose(p[1],1.3) or np.isclose(p[1],1.7) for p in poses)
    candidates=candidate_poses(poses,{'max_candidates':5},'y')
    assert len(candidates)==5


def test_marginal_gain_no_duplicate_coverage():
    masks=np.array([[1,1,0,0],[1,1,0,0],[0,0,1,0]],bool)
    chosen,gains,total=greedy_coverage(np.packbits(masks,axis=1),4,4)
    assert chosen==[0,2] and gains==[.5,.25] and total==.75


def test_area_weighted_sampling_and_determinism():
    # Areas 0.5 and 4.5: the larger triangle should get ~90% of samples.
    v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[3,0,1],[0,3,1]])
    f=np.array([[0,1,2],[3,4,5]])
    a=sample_surface(v,f,10000,42);b=sample_surface(v,f,10000,42)
    assert np.array_equal(a['points'],b['points'])
    assert .88<(a['triangle_ids']==1).mean()<.92
    assert np.isclose(a['area_weights'].sum(),5)


def test_fewer_than_four_and_zero_views():
    v,f=room()
    poses,report,_=select_global_views(v,f,{'grid_spacing_m':1,'max_candidates':2,'surface_samples':1000})
    assert len(poses)<=2 and report['status']=='insufficient_valid_views'
    none,report,_=select_global_views(v,f,{'min_surface_clearance_m':10,'surface_samples':100})
    assert none==[] and report['status']=='insufficient_valid_views'


def test_pose_format_determinism_and_no_gt_inputs():
    v,f=room();cfg={'grid_spacing_m':1,'max_candidates':12,'surface_samples':500,'random_seed':42}
    a,_,_=select_global_views(v,f,cfg);b,_,_=select_global_views(v,f,cfg)
    assert a and len(a)<=4
    assert all(set(p)=={'name','pos','target'} and np.isfinite(p['pos']).all() for p in a)
    assert all(np.array_equal(x['pos'],y['pos']) and np.array_equal(x['target'],y['target']) for x,y in zip(a,b))


def test_selected_four_not_dropped_by_legacy_subsampling():
    from omnisg.operators.pc_node_first import _select_views
    views=[{'name':f'global_{i}','global_discovery_selected':True} for i in range(4)]
    assert _select_views(views,{'views':{'primary_ring_views':3}})==views
    old=[{'name':f'ring_{i}'} for i in range(4)]+[{'name':'top_0'}]
    assert [v['name'] for v in _select_views(old,{})]==['ring_0','ring_1','ring_3','top_0']


def test_unknown_method_not_silently_enabled():
    with pytest.raises(ValueError,match='global view method'):
        select_global_views(*room(),{'method':'unknown'})


def test_normal_winding_fallback():
    v,f=room();scene=_scene(v,f);samples=sample_surface(v,f,1000)
    pose={'pos':np.array([2,2,1.5]),'target':np.array([3,2,1.5])}
    a=visible_surface(scene,samples,pose)
    flipped={**samples,'normals':-samples['normals']}
    assert np.array_equal(a,visible_surface(scene,flipped,pose))


def test_global_renderer_integration_without_annotation_access(tmp_path,monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    from omnisg.vision.textured_renderer import TexturedMesh
    from omnisg.operators.pc_ingest import pc_render_views
    from omnisg.operators.pc_node_first import _select_views
    v,f=room()
    mesh=TexturedMesh(Path('synthetic.obj'),v,f,np.zeros((len(f),3,2),np.float32),
        np.zeros(len(f),np.int32),(np.full((2,2,3),180,np.uint8),))
    monkeypatch.setattr('omnisg.vision.textured_renderer.find_textured_obj',lambda source:Path('synthetic.obj'))
    monkeypatch.setattr('omnisg.vision.textured_renderer.load_textured_mesh',lambda source:mesh)
    ctx=SimpleNamespace(source_file='synthetic.ply',config={'pointcloud':{
        'pipeline_mode':'node_first','renderer':'textured_uv','render_size':64,
        'global_discovery_view_selection':{'method':'visibility_aware','max_candidates':48,
            'surface_samples':1500,'grid_spacing_m':1,'debug':False}}},
        state={'pc':{'points':v,'faces':f},'pc_dir':str(tmp_path)})
    pc_render_views(ctx)
    assert len(ctx.state['views'])==4
    assert len(_select_views(ctx.state['views'],{}))==4
    assert all(x['index_map'].shape==(64,64) for x in ctx.state['views'])
    assert not (tmp_path/'global_discovery_views').exists()


def test_quality_diagnostic_near_far_and_angle():
    # The diagnostic is not used by the V1 selector.
    import importlib.util
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'scripts/smoke_global_discovery_views.py'
    spec=importlib.util.spec_from_file_location('qagvs_smoke',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    sample={'points':np.array([[0.,0,0]]),'normals':np.array([[0.,0,1]])}
    near={'pos':np.array([0.,0,1]),'target':np.array([0.,0,0])}
    far={'pos':np.array([0.,0,10]),'target':np.array([0.,0,0])}
    grazing={'pos':np.array([1.,0,.1]),'target':np.array([0.,0,0])}
    assert module.quality(sample,np.array([0]),near)[0]>module.quality(sample,np.array([0]),far)[0]
    assert module.quality(sample,np.array([0]),near)[0]>module.quality(sample,np.array([0]),grazing)[0]
