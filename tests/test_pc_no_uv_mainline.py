"""The dual-round / V2 node stage and the pair-view relation stage must run on a plain
vertex-coloured triangle mesh (e.g. ScanNet++): neither selector actually needs UV."""
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from plyfile import PlyData, PlyElement

from omnisg.core.context import PipelineContext
from omnisg.operators.pc_ingest import pc_load, pc_render_views


def _write_plain_mesh(path):
    """A small vertex-coloured box (8 vertices, 12 triangles); no UV, no sibling OBJ."""
    v = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], np.float32)
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], np.int32)
    vert = np.zeros(len(v), dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
                                   ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
    vert['x'], vert['y'], vert['z'] = v[:, 0], v[:, 1], v[:, 2]
    vert['red'], vert['green'], vert['blue'] = 200, 120, 60
    face = np.zeros(len(f), dtype=[('vertex_indices', 'i4', (3,))])
    face['vertex_indices'] = f
    PlyData([PlyElement.describe(vert, 'vertex'), PlyElement.describe(face, 'face')]).write(str(path))
    return v


def _ctx(path, tmp_path, **pointcloud):
    cfg = {'pipeline_mode': 'node_first', 'renderer': 'legacy', 'render_size': 64,
           'densify_points': 0, 'artifact_dir': str(tmp_path / 'art'), **pointcloud}
    return PipelineContext(modality='pointcloud', source_file=str(path), model='mock',
                           config={'pointcloud': cfg})


def _stub_selection(captured):
    def fake(vertices, faces, cfg, *args, **kwargs):
        captured['vertices'] = np.asarray(vertices)
        pose = {'name': 'global_0000', 'pos': np.array([0.5, 0.5, 4.0]),
                'target': np.array([0.5, 0.5, 0.5])}
        return [pose], {'status': 'complete', 'surface_coverage': 0.5}, None
    return fake


@pytest.mark.parametrize('method', ['quality_aware', 'visibility_aware'])
def test_global_selection_accepts_plain_mesh(tmp_path, monkeypatch, method):
    ply = tmp_path / 'mesh.ply'
    verts = _write_plain_mesh(ply)
    captured = {}
    monkeypatch.setattr('omnisg.vision.global_discovery_views.select_global_views',
                        _stub_selection(captured))
    ctx = _ctx(ply, tmp_path, global_discovery_view_selection={'method': method})
    ctx = pc_render_views(pc_load(ctx))
    assert np.allclose(captured['vertices'], verts)          # the mesh's own vertices
    assert ctx.state['render_backend'] == 'legacy_mesh'
    assert len(ctx.state['views']) == 1 and ctx.state['views'][0]['global_discovery_selected']


def test_dual_round_accepts_plain_mesh(tmp_path, monkeypatch):
    ply = tmp_path / 'mesh.ply'
    verts = _write_plain_mesh(ply)
    captured = {}

    def fake_dual(vertices, faces, cfg, size, render_faces):
        captured['vertices'] = np.asarray(vertices)
        pose = {'name': 'overview_0', 'pos': np.array([0.5, 0.5, 4.0]),
                'target': np.array([0.5, 0.5, 0.5]), 'discovery_role': 'overview'}
        return [pose], {'status': 'complete', 'surface_coverage': 0.5}, None

    monkeypatch.setattr('omnisg.operators.pc_dual_discovery.dual_camera_specs', fake_dual)
    ctx = _ctx(ply, tmp_path, global_discovery_view_selection={'method': 'dual_round'})
    ctx = pc_render_views(pc_load(ctx))
    assert np.allclose(captured['vertices'], verts)
    assert ctx.state['views'][0]['discovery_role'] == 'overview'


def test_global_selection_needs_faces_when_mesh_was_thinned(tmp_path):
    ply = tmp_path / 'mesh.ply'
    _write_plain_mesh(ply)
    # max_points below the vertex count thins the points and drops the faces
    ctx = _ctx(ply, tmp_path, max_points=3,
               global_discovery_view_selection={'method': 'quality_aware'})
    with pytest.raises(ValueError, match='triangle mesh'):
        pc_render_views(pc_load(ctx))


# ------------------------------------------------------------ relation-stage pair views
def _pair_ctx(tmp_path, renderer='legacy'):
    """Two separate triangles A and B, both visible from a camera looking down the z axis."""
    pts = np.array([[-.5, 0, 1], [-.2, 0, 1], [-.35, .3, 1],
                    [.2, 0, 1], [.5, 0, 1], [.35, .3, 1]], np.float32)
    faces = np.array([[0, 1, 2], [3, 4, 5]], np.uint32)
    ply = tmp_path / 'scan.ply'; ply.write_bytes(b'')            # no sibling OBJ next to it
    return SimpleNamespace(
        config={'pointcloud': {'renderer': renderer,
                               'relationship_view_selection': {'method': 'visibility_aware',
                                                               'width': 96, 'height': 96}}},
        source_file=str(ply), model='mock',
        state={'pc': {'points': pts, 'colors': np.full((6, 3), 180, np.uint8), 'faces': faces, 'n_base': 6},
               'instances': [{'label': 'a', 'point_idx': np.array([0, 1, 2])},
                             {'label': 'b', 'point_idx': np.array([3, 4, 5])}],
               'instance_of_point': np.array([0, 0, 0, 1, 1, 1]), 'pc_dir': str(tmp_path)})


def test_pair_views_render_without_uv(tmp_path, monkeypatch):
    from omnisg.vision import relationship_views as rv
    built = {}

    class Stub:
        def __init__(self, vertices, faces, cfg):
            built['vertices'] = np.asarray(vertices)

        def select(self, a_idx, b_idx):
            return [{'pos': [0.0, 0.15, 3.0], 'target': [0.0, 0.15, 1.0]}], {'status': 'ok'}

    monkeypatch.setattr(rv, 'PairViewSelector', Stub)
    ctx = _pair_ctx(tmp_path)
    out = rv.relationship_pair_image(ctx, 0, 1)
    assert out is not None and (tmp_path / 'relationship_views/pair_0_1/view_0/rgb.png').exists()
    assert len(built['vertices']) == 6                           # plain mesh vertices, no OBJ needed
    with Image.open(out) as im:
        assert im.width > 0


def test_pair_views_textured_uv_renderer_still_requires_uv(tmp_path):
    from omnisg.vision import relationship_views as rv
    ctx = _pair_ctx(tmp_path, renderer='textured_uv')
    with pytest.raises(ValueError, match='UV-textured'):
        rv.relationship_pair_image(ctx, 0, 1)


def test_pair_views_need_faces(tmp_path):
    from omnisg.vision import relationship_views as rv
    ctx = _pair_ctx(tmp_path)
    ctx.state['pc']['faces'] = None
    with pytest.raises(ValueError, match='triangle faces'):
        rv.relationship_pair_image(ctx, 0, 1)
