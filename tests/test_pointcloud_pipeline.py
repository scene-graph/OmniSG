"""M5-a tests：点云 pipeline（mock VLM，合成室内场景）。

合成场景（颜色即 mock 命名协议的键）：灰色地板 4×4m、白墙（y=-2 面）、
棕色桌体（0.08–0.72m，立在地板上）、红色箱子（桌面上方 6cm 接触间隙）。
几何分割后端下预期 4 个实例；关系由 3DSSG 定义的几何规则得出。
"""
import numpy as np
import pytest

from omnisg import parse

PC_PIPELINE = ["pc_load", "pc_render_views", "pc_instance_seg",
               "pc_label", "pc_relations", "pc_build_graph"]


def _plane(x0, x1, y0, y1, z, step=0.03):
    xs = np.arange(x0, x1, step)
    ys = np.arange(y0, y1, step)
    gx, gy = np.meshgrid(xs, ys)
    return np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)], axis=1)


def _box_surface(cx, cy, z0, z1, w, d, step=0.03):
    """长方体六面采样（无底面）。"""
    x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - d / 2, cy + d / 2
    faces = [_plane(x0, x1, y0, y1, z1, step)]  # 顶面
    zs = np.arange(z0, z1, step)
    for y in (y0, y1):
        xs = np.arange(x0, x1, step)
        gx, gz = np.meshgrid(xs, zs)
        faces.append(np.stack([gx.ravel(), np.full(gx.size, y), gz.ravel()], axis=1))
    for x in (x0, x1):
        ys = np.arange(y0, y1, step)
        gy, gz = np.meshgrid(ys, zs)
        faces.append(np.stack([np.full(gy.size, x), gy.ravel(), gz.ravel()], axis=1))
    return np.concatenate(faces)


def _write_ply(path, points, colors):
    from plyfile import PlyData, PlyElement

    vertex = np.zeros(len(points), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"),
                                          ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    vertex["x"], vertex["y"], vertex["z"] = points.T
    vertex["red"], vertex["green"], vertex["blue"] = colors.T
    PlyData([PlyElement.describe(vertex, "vertex")]).write(str(path))


@pytest.fixture
def demo_scene(tmp_path):
    parts, cols = [], []

    def add(pts, rgb):
        parts.append(pts)
        cols.append(np.tile(np.array(rgb, dtype=np.uint8), (len(pts), 1)))

    add(_plane(-2, 2, -2, 2, 0.0), (128, 128, 128))            # 地板（灰）
    wall = _plane(-2, 2, 0.10, 2.5, 0.0)                        # 白墙 y=-2
    add(np.stack([wall[:, 0], np.full(len(wall), -2.0), wall[:, 1]], axis=1),
        (235, 235, 235))
    add(_box_surface(0.8, 0.5, 0.08, 0.72, 1.0, 0.6), (130, 92, 60))   # 桌（棕）
    add(_box_surface(0.8, 0.5, 0.78, 1.08, 0.3, 0.3), (200, 60, 60))   # 箱（红）
    path = tmp_path / "scene.ply"
    _write_ply(path, np.concatenate(parts).astype(np.float32),
               np.concatenate(cols))
    return str(path)


PC_CONFIG = {"pointcloud": {"seg": "geometric", "cluster_eps": 0.045,
                            "cluster_min_points": 6, "ring_views": 6}}


def test_parse_pointcloud_mock_end_to_end(demo_scene):
    graph = parse(demo_scene, model="mock", config=PC_CONFIG)
    assert graph.meta.modality == "pointcloud"
    assert graph.meta.pipeline == PC_PIPELINE
    assert sorted(n.label for n in graph.nodes) == ["box", "floor", "table", "wall"]
    by_label = {n.label: n for n in graph.nodes}
    # 双粒度命名：label=3DSSG 词表，raw=自然语言（mock 表）
    assert by_label["table"].raw_label == "wooden table"

    # 关系：几何规则按 3DSSG 定义
    triples = {(graph.node(e.subject).label, e.predicate, graph.node(e.object).label)
               for e in graph.edges}
    assert ("table", "standing on", "floor") in triples
    assert ("box", "supported by", "table") in triples
    # raw_predicate 自然语言变体
    box_edge = next(e for e in graph.edges
                    if graph.node(e.subject).label == "box"
                    and e.predicate == "supported by")
    assert box_edge.raw_predicate == "on"

    # grounding：竖直朝上 OBB + 点索引 sidecar
    for node in graph.nodes:
        g = node.grounding
        assert g is not None and g.type == "pc_segment"
        assert g.bbox3d is not None and len(g.bbox3d.center) == 3
        assert g.point_indices_uri
    box3d = by_label["box"].grounding.bbox3d
    assert max(box3d.size[0], box3d.size[1]) == pytest.approx(0.3, abs=0.1)

    # viewer artifacts 落盘
    from pathlib import Path
    pc_dir = Path(demo_scene).parent / "scene_omnisg"
    for name in ("points.bin", "colors.bin", "instances.bin", "instances.npz"):
        assert (pc_dir / name).exists()
    # instances.bin 与点数对齐（uint16）
    n_pts = (pc_dir / "points.bin").stat().st_size // 12
    assert (pc_dir / "instances.bin").stat().st_size == n_pts * 2


def test_load_ply_gt_instances(tmp_path):
    from plyfile import PlyData, PlyElement

    from omnisg.vision.pointcloud import load_pointcloud

    vertex = np.zeros(100, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"),
                                  ("objectId", "u2")])
    vertex["x"] = np.arange(100) * 0.01
    vertex["objectId"] = np.repeat([1, 2], 50)
    path = tmp_path / "gt.ply"
    PlyData([PlyElement.describe(vertex, "vertex")]).write(str(path))
    data = load_pointcloud(str(path))
    assert data["gt_instance"] is not None
    assert set(data["gt_instance"].tolist()) == {1, 2}
    assert data["colors"] is None


def test_render_view_index_map_roundtrip():
    from omnisg.vision.pointcloud import backproject_mask, render_view

    points = np.array([[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0]], dtype=np.float32)
    colors = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.uint8)
    rgb, index_map = render_view(points, colors, cam_pos=np.array([0.1, 0.1, 3.0]),
                                 target=np.array([0.1, 0.1, 0.0]),
                                 width=200, height=200)
    seen = set(index_map[index_map >= 0].tolist())
    assert seen == {0, 1, 2}  # 三个点都可见且映射到自身下标
    mask = np.zeros((200, 200), dtype=bool)
    mask[index_map == 1] = True
    assert backproject_mask(mask, index_map).tolist() == [1]


def test_upright_obb_rotated_box():
    from omnisg.vision.pointcloud import upright_obb

    rng = np.random.default_rng(0)
    pts = rng.uniform([-1, -0.25, 0], [1, 0.25, 0.5], size=(2000, 3)).astype(np.float64)
    yaw = np.deg2rad(30)
    rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    pts[:, :2] = pts[:, :2] @ rot.T
    obb = upright_obb(pts.astype(np.float32))
    dims = sorted(obb["size"][:2])
    assert dims[0] == pytest.approx(0.5, abs=0.08)
    assert dims[1] == pytest.approx(2.0, abs=0.1)
    assert abs(abs(obb["yaw"]) - yaw) < 0.1 or abs(abs(obb["yaw"]) - (np.pi - yaw)) < 0.1


def test_detect_modality_pointcloud(tmp_path):
    from omnisg.core.planner import detect_modality

    p = tmp_path / "x.ply"
    p.write_text("ply")
    assert detect_modality(str(p)) == "pointcloud"
