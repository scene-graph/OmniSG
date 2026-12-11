"""The default config must give the CLI / SDK the same pipelines as the web demo."""
from pathlib import Path

import yaml

import omnisg
from omnisg import _prepare_config

ROOT = Path(__file__).resolve().parents[1]


def _default():
    return yaml.safe_load((ROOT / "configs/config.yaml").read_text(encoding="utf-8"))


def test_defaults_are_node_first(monkeypatch):
    monkeypatch.chdir(ROOT)
    cfg = _default()
    assert cfg["image"]["pipeline_mode"] == "node_first_pairwise"
    assert cfg["image"]["node_first"]["sam3_grounding"]["enabled"] is True
    assert cfg["video"]["pipeline_mode"] == "node_first"
    assert cfg["pointcloud"]["pipeline_mode"] == "node_first"
    assert cfg["rgbd"]["pipeline_mode"] == "node_first"
    assert (ROOT / cfg["pointcloud"]["node_first_config"]).exists()


def test_pointcloud_node_first_uses_main_pipeline_file(monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(omnisg, "_sam3_ready", lambda d: True)
    cfg, notes = _prepare_config(_default(), "pointcloud", "mock")
    main = yaml.safe_load((ROOT / "configs/config.pointcloud-scannetpp-mainline.yaml").read_text())
    assert cfg["pointcloud"]["pipeline_mode"] == "node_first"
    assert cfg["pointcloud"]["global_discovery_view_selection"]["method"] == "triple_round"
    assert cfg["pointcloud"]["renderer"] == "auto"
    assert cfg["pointcloud"]["relationship_prediction"] == main["pointcloud"]["relationship_prediction"]
    assert notes == []


def test_rgbd_node_first_keeps_tsdf_settings(monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(omnisg, "_sam3_ready", lambda d: True)
    default = _default()
    cfg, _ = _prepare_config(default, "rgbd", "mock")
    assert cfg["rgbd"]["pipeline_mode"] == "node_first"
    assert cfg["rgbd"]["tsdf"] == default["rgbd"]["tsdf"]
    assert cfg["pointcloud"]["renderer"] == "legacy"
    assert cfg["pointcloud"]["global_discovery_view_selection"]["method"] == "triple_round"


def test_pointcloud_original_is_untouched(monkeypatch):
    monkeypatch.chdir(ROOT)
    default = _default()
    default["pointcloud"]["pipeline_mode"] = "original"
    cfg, _ = _prepare_config(default, "pointcloud", "mock")
    assert cfg is default


def test_sam3_falls_back_with_mock(monkeypatch):
    monkeypatch.chdir(ROOT)
    for modality in ("image", "video"):
        default = _default()
        cfg, notes = _prepare_config(default, modality, "mock")
        assert cfg["image"]["node_first"]["sam3_grounding"]["enabled"] is False
        assert any("mock" in n for n in notes)
        # the caller's dict is not modified
        assert default["image"]["node_first"]["sam3_grounding"]["enabled"] is True


def test_sam3_falls_back_without_weights(monkeypatch, tmp_path):
    monkeypatch.chdir(ROOT)
    default = _default()
    default["image"]["node_first"]["sam3_grounding"]["checkpoint_dir"] = str(tmp_path / "missing")
    cfg, notes = _prepare_config(default, "image", "gpt-4o")
    assert cfg["image"]["node_first"]["sam3_grounding"]["enabled"] is False
    assert any("omnisg models download sam3" in n for n in notes)


def test_sam3_kept_when_weights_present(monkeypatch, tmp_path):
    monkeypatch.chdir(ROOT)
    (tmp_path / "config.json").write_text("{}")
    default = _default()
    default["image"]["node_first"]["sam3_grounding"]["checkpoint_dir"] = str(tmp_path)
    cfg, notes = _prepare_config(default, "image", "gpt-4o")
    assert cfg["image"]["node_first"]["sam3_grounding"]["enabled"] is True
    assert notes == []


def test_text_is_untouched(monkeypatch):
    monkeypatch.chdir(ROOT)
    default = _default()
    cfg, notes = omnisg._prepare_config(default, "text", "mock")
    assert cfg is default and notes == []


def _write_ply(path, with_faces):
    import numpy as np
    from plyfile import PlyData, PlyElement
    v = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0)], dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    elements = [PlyElement.describe(v, "vertex")]
    if with_faces:
        f = np.array([([0, 1, 2],)], dtype=[("vertex_indices", "i4", (3,))])
        elements.append(PlyElement.describe(f, "face"))
    PlyData(elements).write(str(path))


def test_point_cloud_without_faces_uses_original_route(monkeypatch, tmp_path):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(omnisg, "_sam3_ready", lambda d: True)
    cloud, mesh = tmp_path / "cloud.ply", tmp_path / "mesh.ply"
    _write_ply(cloud, False)
    _write_ply(mesh, True)
    default = _default()
    cfg, notes = _prepare_config(default, "pointcloud", "mock", str(cloud))
    assert cfg["pointcloud"]["pipeline_mode"] == "original"
    assert cfg["pointcloud"]["seg"] == default["pointcloud"]["seg"]
    assert any("no triangle faces" in n for n in notes)
    assert default["pointcloud"]["pipeline_mode"] == "node_first"
    cfg, notes = _prepare_config(default, "pointcloud", "mock", str(mesh))
    assert cfg["pointcloud"]["global_discovery_view_selection"]["method"] == "triple_round"
    cfg, _ = _prepare_config(default, "pointcloud", "mock", str(tmp_path / "scan.pcd"))
    assert cfg["pointcloud"]["pipeline_mode"] == "original"


def test_3d_node_first_needs_sam3(monkeypatch, tmp_path):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(omnisg, "_sam3_ready", lambda d: False)
    mesh = tmp_path / "mesh.ply"
    _write_ply(mesh, True)
    for modality, source in (("pointcloud", str(mesh)), ("rgbd", None)):
        cfg, notes = _prepare_config(_default(), modality, "mock", source)
        assert cfg[modality]["pipeline_mode"] == "original"
        assert any("omnisg models download sam3" in n for n in notes)
