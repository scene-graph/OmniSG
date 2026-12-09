"""Optional first-round ceiling_up / top_down views and the triple-round point-cloud discovery."""
import json

import numpy as np
import pytest
from plyfile import PlyData, PlyElement

from omnisg.core.context import PipelineContext
from omnisg.operators.pc_dual_discovery import extra_round1_specs
from omnisg.operators.pc_ingest import pc_load, pc_render_views
from omnisg.operators.pc_node_first import pc_node_first_views

FLOOR, TABLE, CEILING, LAMP = (0, 4), (4, 8), (8, 12), (12, 16)   # vertex index ranges of the quads


def _room(path):
    """4 x 3 m room: floor (z=0), table (z=0.8), ceiling (z=2.5), steep hanging lamp (z 1.7-2.3), 4 walls."""
    quads = [[(0, 0, 0), (4, 0, 0), (4, 3, 0), (0, 3, 0)],
             [(1.5, 1, .8), (2.5, 1, .8), (2.5, 2, .8), (1.5, 2, .8)],
             [(0, 0, 2.5), (4, 0, 2.5), (4, 3, 2.5), (0, 3, 2.5)],
             [(1.85, 1.2, 1.7), (2.15, 1.2, 2.3), (2.15, 1.8, 2.3), (1.85, 1.8, 1.7)],
             [(0, 0, 0), (4, 0, 0), (4, 0, 2.5), (0, 0, 2.5)], [(0, 3, 0), (4, 3, 0), (4, 3, 2.5), (0, 3, 2.5)],
             [(0, 0, 0), (0, 3, 0), (0, 3, 2.5), (0, 0, 2.5)], [(4, 0, 0), (4, 3, 0), (4, 3, 2.5), (4, 0, 2.5)]]
    v = np.array([p for q in quads for p in q], np.float32)
    f = np.array([[b, b+1, b+2] for b in range(0, len(v), 4)] + [[b, b+2, b+3] for b in range(0, len(v), 4)], np.int32)
    vert = np.zeros(len(v), dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
                                   ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
    vert['x'], vert['y'], vert['z'] = v.T
    vert['red'] = 200
    face = np.zeros(len(f), dtype=[('vertex_indices', 'i4', (3,))])
    face['vertex_indices'] = f
    PlyData([PlyElement.describe(vert, 'vertex'), PlyElement.describe(face, 'face')]).write(str(path))
    return v


def test_specs_geometry():
    v = np.array([[x, y, z] for x in (0, 4) for y in (0, 3) for z in (0, 2.5)] * 30, float)
    top, up = extra_round1_specs(v, ['top_down', 'ceiling_up'])
    assert top['name'] == 'top_down' and up['name'] == 'ceiling_up'
    assert all(s['discovery_role'] == 'round1_extra' for s in (top, up))
    # top_down: straight down, above the walls, the 4 m side fits in a 60 deg view
    assert np.allclose(top['pos'][:2], top['target'][:2]) and top['pos'][2] > 2.5
    assert top['pos'][2] >= 2.1 / np.tan(np.radians(30)) - 1e-6
    assert not top.get('keep_ceiling') and top['max_face_z'] == pytest.approx(1.25)
    # ceiling_up: straight up, ceiling kept, only upper-half faces, camera below the cut
    assert np.allclose(up['pos'][:2], up['target'][:2]) and up['target'][2] > up['pos'][2]
    assert up['keep_ceiling'] and up['min_face_z'] == pytest.approx(1.25)
    assert up['pos'][2] <= up['min_face_z'] - .1 + 1e-9
    assert up['fov_deg'] == 90
    assert extra_round1_specs(v, []) == []
    with pytest.raises(ValueError, match='extra_round1_views'):
        extra_round1_specs(v, ['side'])


def test_render_ceiling_kept_only_for_ceiling_up(tmp_path, monkeypatch):
    ply = tmp_path / 'room.ply'
    _room(ply)
    detail = {'name': 'q0', 'pos': np.array([2., 1.5, 1.6]), 'target': np.array([2., 1.5, 0.])}
    monkeypatch.setattr('omnisg.vision.global_discovery_views.select_global_views',
                        lambda *a, **k: ([detail], {'status': 'complete', 'surface_coverage': .5}, None))
    cfg = {'pipeline_mode': 'node_first', 'renderer': 'legacy', 'render_size': 96,
           'densify_points': 0, 'artifact_dir': str(tmp_path / 'art'),
           'global_discovery_view_selection': {'method': 'dual_round',
                                               'extra_round1_views': ['ceiling_up', 'top_down']}}
    ctx = PipelineContext(modality='pointcloud', source_file=str(ply), model='mock',
                          config={'pointcloud': cfg})
    ctx = pc_render_views(pc_load(ctx))
    views = {v['name']: v for v in ctx.state['views']}
    assert {'ceiling_up', 'top_down'} <= set(views)
    assert all(views[n]['discovery_role'] == 'round1_extra' and views[n]['global_discovery_selected']
               for n in ('ceiling_up', 'top_down'))

    def hits(name, rng):
        ids = views[name]['index_map']
        return int(((ids >= rng[0]) & (ids < rng[1])).sum())
    assert hits('ceiling_up', CEILING) > 0
    assert hits('ceiling_up', TABLE) == 0 and hits('ceiling_up', FLOOR) == 0
    assert hits('top_down', CEILING) == 0          # ceiling still stripped for every other view
    assert hits('top_down', TABLE) > 0 and hits('top_down', FLOOR) > 0
    assert hits('ceiling_up', LAMP) > 0 and hits('top_down', LAMP) == 0   # top_down: lower half only
    poses = json.loads((tmp_path / 'art').glob('**/camera_poses.json').__next__().read_text())
    roles = {p['name']: p.get('discovery_role') for p in poses['views']}
    assert roles['ceiling_up'] == roles['top_down'] == 'round1_extra'


def test_extras_join_round1_and_sam3(tmp_path, monkeypatch):
    from omnisg.core import runner
    from omnisg import llm
    first_round, second_images = [], []

    def first(child, steps):
        child.state['node_candidates'] = [{'temp_id': 'n001', 'raw_label': 'lamp',
                                           'attributes': [], 'discovery_confidence': .9}]
        first_round.append(child.source_file)
        return child

    def chat(self, system, user, images=None):
        assert len(first_round) == 6                 # extras finish before round 2 starts
        second_images.append(images)
        target = json.loads(user)['target_view_id']
        return {'target_view_id': target, 'nodes': []}
    monkeypatch.setattr(runner, 'run', first)
    monkeypatch.setattr(llm, 'resolve_model', lambda *a: {'name': 'mock', 'provider': 'mock'})
    monkeypatch.setattr(llm.LLMClient, 'chat_json', chat)
    roles = [('overview', 4), ('auxiliary', 4), ('detail', 2)]
    views = [{'name': f'{r}_{i}', 'path': f'{r}_{i}.png', 'coverage': .9, 'discovery_role': r,
              'global_discovery_selected': True} for r, n in roles for i in range(n)]
    views += [{'name': n, 'path': f'{n}.png', 'coverage': .9, 'discovery_role': 'round1_extra',
               'global_discovery_selected': True} for n in ('ceiling_up', 'top_down')]
    ctx = PipelineContext(modality='pointcloud', model='mock', config={
        'pointcloud': {'global_discovery_view_selection': {'method': 'dual_round'},
                       'node_first': {'local_views': {'enabled': False}}},
        'image': {'node_first': {}}},
        state={'pc_dir': str(tmp_path), 'views': [v for v in views if v['discovery_role'] != 'auxiliary'],
               'pc_node_first_auxiliary_views': [v for v in views if v['discovery_role'] == 'auxiliary']})
    pc_node_first_views(ctx)
    assert sorted(first_round) == sorted([f'overview_{i}.png' for i in range(4)] + ['ceiling_up.png', 'top_down.png'])
    assert all(imgs[:4] == [f'auxiliary_{i}.png' for i in range(4)] for imgs in second_images)
    assert len(second_images) == 2
    summary = json.loads((tmp_path / 'node_first/dual_round_summary.json').read_text())
    assert summary['first_round_views'] == 6
    assert summary['first_round_extra_views'] == ['ceiling_up', 'top_down']
    inventory = json.loads((tmp_path / 'node_first/round1_unverified_inventory.json').read_text())
    assert {n['source_view'] for n in inventory['existing_nodes']} >= {'ceiling_up', 'top_down'}

    # SAM3 searches the extras' concepts on the extras themselves (never on auxiliary views)
    from PIL import Image
    from omnisg.vision import sam3_backend
    from omnisg.operators.pc_node_first import pc_node_first_masks
    queried = []
    for view in ctx.state['views']:
        p = tmp_path / view['path']
        Image.new('RGB', (16, 16)).save(p)
        view['path'] = str(p)
    ctx.state['pc'] = {'points': np.zeros((1, 3))}
    monkeypatch.setattr(sam3_backend, 'segment_concept', lambda path, c, **k: queried.append(path) or [])
    with pytest.raises(RuntimeError, match='no full-image SAM3 candidates'):
        pc_node_first_masks(ctx)
    assert any(q.endswith('ceiling_up.png') for q in queried)
    assert any(q.endswith('top_down.png') for q in queried)
    assert not any('auxiliary' in q for q in queried)


# ------------------------------------------------------------------ triple_round
def test_target_system_variants():
    from omnisg.operators.pc_dual_discovery import TARGET_SYSTEM, target_system
    assert target_system(4) == TARGET_SYSTEM
    single = target_system(0)
    assert 'AUXILIARY' not in single and single.endswith(TARGET_SYSTEM.split('visible in the TARGET. Never', 1)[1].split('\n', 1)[1])
    assert 'with 3 AUXILIARY views' in target_system(3) and 'fifth' not in target_system(3)


def test_auxiliary_camera_validation():
    from omnisg.operators.pc_dual_discovery import validate_auxiliary_specs
    # closed 4 x 3 x 2.5 m box room (12 triangles)
    v = np.array([[x, y, z] for x in (0, 4) for y in (0, 3) for z in (0, 2.5)], float)
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    centre = np.array([2., 1.5, 1.2])
    specs = [{'name': 'good', 'pos': np.array([3., 1.5, 1.8]), 'target': centre, 'discovery_role': 'auxiliary'},
             {'name': 'in_wall', 'pos': np.array([2., .05, 1.8]), 'target': centre, 'discovery_role': 'auxiliary'},
             {'name': 'outside', 'pos': np.array([2., -2., 4.]), 'target': centre, 'discovery_role': 'auxiliary'}]
    kept, records = validate_auxiliary_specs(specs, v, f)
    status = {r['name']: r for r in records}
    assert status['good']['status'] == 'kept' and status['good']['original_rejection'] is None
    assert status['in_wall']['status'] == 'moved' and status['in_wall']['original_rejection'] == 'insufficient_clearance'
    assert status['outside']['original_rejection'] == 'outside_scene_bounds'
    for spec in kept:
        assert np.all(spec['pos'] > 0.15) and np.all(spec['pos'] < [3.85, 2.85, 2.35])


def test_triple_round_order_context_and_segmentation(tmp_path, monkeypatch):
    from omnisg.core import runner
    from omnisg import llm
    first_round, calls = [], []

    def first(child, steps):
        child.state['node_candidates'] = [{'temp_id': 'n001', 'raw_label': 'lamp',
                                           'attributes': [], 'discovery_confidence': .9}]
        first_round.append(child.source_file)
        return child

    def chat(self, system, user, images=None):
        request = json.loads(user)
        calls.append((request, images, system, len(first_round)))
        target = request['target_view_id']
        return {'target_view_id': target, 'nodes': [{'label': 'chair', 'source_view': target, 'confidence': .7}]}
    monkeypatch.setattr(runner, 'run', first)
    monkeypatch.setattr(llm, 'resolve_model', lambda *a: {'name': 'mock', 'provider': 'mock'})
    monkeypatch.setattr(llm.LLMClient, 'chat_json', chat)
    roles = [('overview', 4), ('auxiliary', 3), ('detail', 4)]       # one auxiliary dropped
    views = [{'name': f'{r}_{i}', 'path': f'{r}_{i}.png', 'coverage': .9, 'discovery_role': r,
              'global_discovery_selected': True} for r, n in roles for i in range(n)]
    views += [{'name': n, 'path': f'{n}.png', 'coverage': .9, 'discovery_role': 'round1_extra',
               'global_discovery_selected': True} for n in ('ceiling_up', 'top_down')]
    ctx = PipelineContext(modality='pointcloud', model='mock', config={
        'pointcloud': {'global_discovery_view_selection': {'method': 'triple_round'},
                       'node_first': {'local_views': {'enabled': False}, 'views': {'max_workers': 1}}},
        'image': {'node_first': {}}},
        state={'pc_dir': str(tmp_path), 'views': list(views),
               'pc_node_first_auxiliary_views': [v for v in views if v['discovery_role'] == 'auxiliary']})
    pc_node_first_views(ctx)
    assert len(first_round) == 6
    second = [c for c in calls if c[0]['target_view_id'].startswith('auxiliary')]
    third = [c for c in calls if c[0]['target_view_id'].startswith('detail')]
    assert len(second) == 3 and len(third) == 4
    assert calls.index(third[0]) > calls.index(second[-1])        # round 3 after all of round 2
    for request, images, system, done in second:
        assert images == [request['target_view_id'] + '.png'] and 'AUXILIARY' not in system
        assert {n['candidate_id'].split('__')[0] for n in request['existing_nodes']} == {'round1'}
    for request, images, system, done in third:
        assert images == [f'auxiliary_{i}.png' for i in range(3)] + [request['target_view_id'] + '.png']
        assert 'with 3 AUXILIARY views' in system
        assert {n['candidate_id'].split('__')[0] for n in request['existing_nodes']} == {'round1', 'round2'}
    rows = ctx.state['pc_node_first_view_results']
    assert len(rows) == 13 and sorted({r['discovery_round'] for r in rows}) == [1, 2, 3]
    summary = json.loads((tmp_path / 'node_first/triple_round_summary.json').read_text())
    assert summary['segmentation_views'] == 13 and summary['model_calls'] == 13
    assert [r['round'] for r in summary['rounds']] == [1, 2, 3]

    from PIL import Image
    from omnisg.vision import sam3_backend
    from omnisg.operators.pc_node_first import pc_node_first_masks
    queried = set()
    for view in ctx.state['views']:
        p = tmp_path / view['path']
        Image.new('RGB', (16, 16)).save(p)
        view['path'] = str(p)
    ctx.state['pc'] = {'points': np.zeros((1, 3))}
    monkeypatch.setattr(sam3_backend, 'segment_concept', lambda path, c, **k: queried.add(path) or [])
    with pytest.raises(RuntimeError, match='no full-image SAM3 candidates'):
        pc_node_first_masks(ctx)
    assert len(queried) == 13                                    # auxiliary views are segmented too
    assert sum('auxiliary' in q for q in queried) == 3


def test_triple_round_render_keeps_auxiliary_in_views(tmp_path, monkeypatch):
    ply = tmp_path / 'room.ply'
    _room(ply)
    detail = {'name': 'q0', 'pos': np.array([2., 1.5, 1.6]), 'target': np.array([2., 1.5, 0.])}
    monkeypatch.setattr('omnisg.vision.global_discovery_views.select_global_views',
                        lambda *a, **k: ([detail], {'status': 'complete', 'surface_coverage': .5}, None))
    cfg = {'pipeline_mode': 'node_first', 'renderer': 'legacy', 'render_size': 64,
           'densify_points': 0, 'artifact_dir': str(tmp_path / 'art'),
           'global_discovery_view_selection': {'method': 'triple_round',
                                               'extra_round1_views': ['ceiling_up', 'top_down']}}
    ctx = PipelineContext(modality='pointcloud', source_file=str(ply), model='mock',
                          config={'pointcloud': cfg})
    ctx = pc_render_views(pc_load(ctx))
    report = ctx.state['global_discovery_view_report']
    assert report['discovery_mode'] == 'triple_round'
    aux = ctx.state['pc_node_first_auxiliary_views']
    assert aux and all(v in ctx.state['views'] for v in aux)
    assert len(report['auxiliary_validation']) == 4
    assert report['auxiliary_count'] == len(aux)


def test_view_context_reaches_discovery_prompt(tmp_path, monkeypatch):
    from omnisg.core import runner
    from omnisg.operators.image_node_first import DISCOVERY_USER, _discovery_user_prompt
    from omnisg.operators.pc_dual_discovery import VIEW_CONTEXT
    assert _discovery_user_prompt({}) == DISCOVERY_USER            # ordinary images unchanged
    prompt = _discovery_user_prompt({'view_context': VIEW_CONTEXT['ceiling_up']})
    assert prompt.startswith(DISCOVERY_USER) and 'looking straight UP' in prompt
    seen = {}

    def first(child, steps):
        seen[child.source_file] = child.config['image']['node_first'].get('view_context')
        child.state['node_candidates'] = []
        return child
    monkeypatch.setattr(runner, 'run', first)
    views = [{'name': 'overview_0', 'path': 'overview_0.png', 'coverage': .5, 'global_discovery_selected': True},
             {'name': 'top_down', 'path': 'top_down.png', 'coverage': .9, 'global_discovery_selected': True,
              'view_context': VIEW_CONTEXT['top_down']}]
    ctx = PipelineContext(modality='pointcloud', model='mock', config={'pointcloud': {}, 'image': {}},
                          state={'pc_dir': str(tmp_path), 'views': views})
    pc_node_first_views(ctx)
    assert seen['overview_0.png'] is None
    assert 'looking straight DOWN' in seen['top_down.png']
    # specs carry the context into the rendered views
    v = np.array([[x, y, z] for x in (0, 4) for y in (0, 3) for z in (0, 2.5)] * 30, float)
    assert all(s['view_context'] == VIEW_CONTEXT[s['name']] for s in extra_round1_specs(v, ['top_down', 'ceiling_up']))
