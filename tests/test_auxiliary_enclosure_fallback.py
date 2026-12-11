"""Triple-round discovery must not fail on scans without enclosing walls."""
import numpy as np
import pytest

pytest.importorskip("open3d")

from omnisg.operators import pc_dual_discovery as dd


def _floor_with_table():
    # 6 m x 6 m floor plus a small box: no walls, so every enclosure test fails.
    vertices = [[-3, -3, 0], [3, -3, 0], [3, 3, 0], [-3, 3, 0]]
    faces = [[0, 1, 2], [0, 2, 3]]
    base = len(vertices)
    for z in (0.0, 2.5):  # a tall box gives the scene some height
        vertices += [[-.3, -.3, z], [.3, -.3, z], [.3, .3, z], [-.3, .3, z]]
    faces += [[base + 4, base + 5, base + 6], [base + 4, base + 6, base + 7]]
    for i in range(4):
        j = (i + 1) % 4
        faces += [[base + i, base + j, base + 4 + j], [base + i, base + 4 + j, base + 4 + i]]
    return np.asarray(vertices, float), np.asarray(faces, np.int64)


def test_open_scene_keeps_auxiliary_views(monkeypatch):
    vertices, faces = _floor_with_table()
    detail = {"name": "candidate_000", "pos": np.array([2., 2., 1.5]), "target": np.zeros(3)}
    monkeypatch.setattr("omnisg.vision.global_discovery_views.select_global_views",
                        lambda *a, **k: ([detail], {}, None))
    strict, _ = dd.validate_auxiliary_specs(
        [{"name": "a", "pos": np.array([1.5, 0., 2.]), "target": np.array([1.5, 1., 1.])}], vertices, faces)
    assert strict == []  # the enclosure test alone would drop it

    specs, report, _ = dd.dual_camera_specs(vertices, faces, {"method": "triple_round"}, 64, faces)
    assert report["auxiliary_count"] >= 1
    assert all(r["enclosure_check"] == "relaxed_no_enclosed_position"
               for r in report["auxiliary_validation"])
    assert [s["discovery_role"] for s in specs].count("overview") == 4
