"""Dual-round source binding, serial ordering and segmentation isolation."""
import json
from types import SimpleNamespace
import numpy as np
import pytest
from omnisg.core.context import PipelineContext
from omnisg.operators.pc_dual_discovery import dual_camera_specs, validate_target_response
from omnisg.operators.pc_node_first import pc_node_first_views


def test_target_binding_and_same_class():
    response = {'target_view_id': 'detail_0', 'nodes': [
        {'label': 'lamp', 'source_view': 'auxiliary_0'},
        {'label': 'lamp', 'source_view': 'detail_0', 'confidence': .9},
        {'label': 'lamp', 'source_view': 'detail_0', 'confidence': .8},
        {'label': 'chair', 'confidence': float('nan')}]}
    nodes, rejected = validate_target_response(response, 'detail_0', [])
    assert len(nodes) == 2
    assert len({n['temp_id'] for n in nodes}) == 2
    assert [r['reason'] for r in rejected] == ['non_target_source_view', 'invalid_confidence']
    with pytest.raises(ValueError):
        validate_target_response(response, 'detail_1', [])


def test_camera_contract(monkeypatch):
    from omnisg.vision import global_discovery_views as global_views
    poses = [{'name': f'g{i}', 'pos': np.array([i, 1., 2.]),
              'target': np.zeros(3)} for i in range(4)]
    monkeypatch.setattr(global_views, 'select_global_views',
                        lambda *a, **k: (poses, {'status': 'complete'}, {}))
    vertices = np.array([[0, 0, 0], [4, 4, 4]])
    specs, report, _ = dual_camera_specs(vertices, [], {}, 768, [])
    assert len(specs) == 12
    diagonal = np.linalg.norm(vertices[1])
    for spec in specs[:8]:
        scale = .9 if spec['discovery_role'] == 'overview' else .3
        assert np.linalg.norm(spec['pos']-spec['target']) == pytest.approx(scale*diagonal)
    assert report['detail_count'] == 4
    assert all(set(('name', 'pos', 'target')) <= set(p) for p in specs)


@pytest.mark.parametrize('retry', [False, True])
def test_serial_discovery_and_auxiliary_isolation(tmp_path, monkeypatch, retry):
    from omnisg.core import runner
    from omnisg import llm
    completed = []
    requests = []
    def first(child, steps):
        assert steps == [{'id': 'node_discovery', 'op': 'node_first_discovery'}]
        child.state['node_candidates'] = [
            {'temp_id': 'n001', 'raw_label': 'lamp', 'attributes': [],
             'discovery_confidence': .9}]
        completed.append(child.source_file)
        return child
    monkeypatch.setattr(runner, 'run', first)
    monkeypatch.setattr(llm, 'resolve_model', lambda *a: {'name': 'mock', 'provider': 'mock'})
    failed = set()
    def chat(self, system, user, images=None):
        assert len(completed) == 4
        request = json.loads(user)
        requests.append((request, images))
        target = request['target_view_id']
        if retry and target == 'detail_0' and target not in failed:
            failed.add(target)
            return {'target_view_id': 'auxiliary_0', 'nodes': []}
        return {'target_view_id': target, 'nodes': [
            {'label': 'lamp', 'source_view': target, 'confidence': .8,
             'observation_type': 'additional_observation'}]}
    monkeypatch.setattr(llm.LLMClient, 'chat_json', chat)
    views = [{'name': f'{role}_{i}', 'path': f'{role}_{i}.png', 'coverage': .9,
              'discovery_role': role, 'global_discovery_selected': True}
             for role in ['overview', 'auxiliary', 'detail'] for i in range(4)]
    ctx = PipelineContext(modality='pointcloud', model='mock', config={
        'pointcloud': {'global_discovery_view_selection': {'method': 'dual_round'},
                      'node_first': {'local_views': {'enabled': False}}},
        'image': {'node_first': {'supplemental_discovery': {'retry_count': 1}}}},
        state={'pc_dir': str(tmp_path), 'views': [v for v in views if v['discovery_role'] != 'auxiliary'],
               'pc_node_first_auxiliary_views': [v for v in views if v['discovery_role'] == 'auxiliary']})
    pc_node_first_views(ctx)
    rows = ctx.state['pc_node_first_view_results']
    assert len(rows) == 8
    assert all(not r['view'].startswith('auxiliary') for r in rows)
    for request, images in requests:
        assert images[:4] == [f'auxiliary_{i}.png' for i in range(4)]
        assert images[4] == request['target_view_id']+'.png'
        assert all(n['status'] == 'unverified' and n['grounding_status'] == 'pending_sam3'
                   for n in request['existing_nodes'])
    summary = json.loads((tmp_path/'node_first/dual_round_summary.json').read_text())
    assert summary['model_calls'] == (9 if retry else 8)
    assert not summary['sam3_before_second_round']
    assert all(r['nodes'] for r in rows)

    # Run the real SAM3 stage with a fake empty backend: all eight source
    # images must be queried, and no auxiliary image may be queried.
    from PIL import Image
    from omnisg.vision import sam3_backend
    from omnisg.operators.pc_node_first import pc_node_first_masks
    queried = []
    for view in ctx.state['views']:
        image_path = tmp_path / view['path']
        Image.new('RGB', (16, 16)).save(image_path)
        view['path'] = str(image_path)
    ctx.state['pc'] = {'points': np.zeros((1, 3))}
    def segment(path, concept, **kwargs):
        queried.append(path)
        return []
    monkeypatch.setattr(sam3_backend, 'segment_concept', segment)
    with pytest.raises(RuntimeError, match='no full-image SAM3 candidates'):
        pc_node_first_masks(ctx)
    assert len(queried) == 8
    assert all('auxiliary' not in path for path in queried)
