"""RGB-D TSDF reconstruction -> point-cloud node-first input (synthetic posed room)."""
import json

import numpy as np
import pytest
from PIL import Image

o3d = pytest.importorskip("open3d")

from omnisg.core import planner
from omnisg.core.context import PipelineContext
from omnisg.vision.rgbd_tsdf import reconstruct_mesh, select_frames, tsdf_settings

W, H, F = 96, 72, 70.0
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])
BOX_TOP = 0.5


def _room():
    """4 x 4 m floor with 2.5 m walls (open top) and a red 0.5 m box in the middle."""
    parts = []
    floor = o3d.geometry.TriangleMesh.create_box(4, 4, 0.02).translate((-2, -2, -0.02))
    parts.append((floor, (128, 128, 128)))
    for box, shift in [((4, 0.02, 2.5), (-2, -2, 0)), ((4, 0.02, 2.5), (-2, 1.98, 0)),
                       ((0.02, 4, 2.5), (-2, -2, 0)), ((0.02, 4, 2.5), (1.98, -2, 0))]:
        parts.append((o3d.geometry.TriangleMesh.create_box(*box).translate(shift), (90, 140, 200)))
    cube = o3d.geometry.TriangleMesh.create_box(0.5, 0.5, BOX_TOP).translate((-0.25, -0.25, 0))
    parts.append((cube, (220, 30, 30)))
    scene = o3d.t.geometry.RaycastingScene()
    colours = {}
    for mesh, colour in parts:
        colours[scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))] = colour
    return scene, colours


def _pose(pos, target):
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    f = (target - pos) / np.linalg.norm(target - pos)
    r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r)
    d = np.cross(f, r)
    T = np.eye(4); T[:3, :3] = np.stack([r, d, f], axis=1); T[:3, 3] = pos
    return T


def _write_sequence(root, n=12):
    scene, colours = _room()
    (root / "color").mkdir(parents=True); (root / "depth").mkdir()
    v, u = np.mgrid[0:H, 0:W]
    cam_dirs = np.stack([(u - K[0, 2]) / F, (v - K[1, 2]) / F, np.ones_like(u, float)], -1).reshape(-1, 3)
    frames = []
    poses = []
    for i in range(n):                       # orbit looking at the box ...
        a = 2 * np.pi * i / n
        poses.append(_pose([1.4 * np.cos(a), 1.4 * np.sin(a), 1.6], [0, 0, 0.2]))
    for i in range(8):                       # ... and a turn on the spot facing the walls
        a = 2 * np.pi * i / 8
        poses.append(_pose([0.5 * np.cos(a), 0.5 * np.sin(a), 1.5], [2 * np.cos(a), 2 * np.sin(a), 1.4]))
    for i, T in enumerate(poses):
        dirs = cam_dirs @ T[:3, :3].T
        unit = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
        rays = np.concatenate([np.repeat(T[None, :3, 3], len(unit), 0), unit], 1).astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rays))
        t = hit["t_hit"].numpy(); gid = hit["geometry_ids"].numpy()
        z = t * (unit @ T[:3, :3])[:, 2]                 # camera-frame depth
        z[~np.isfinite(z)] = 0
        rgb = np.array([colours.get(int(g), (0, 0, 0)) for g in gid], np.uint8).reshape(H, W, 3)
        Image.fromarray(rgb).save(root / "color" / f"{i:04d}.png")
        Image.fromarray(np.round(z * 1000).astype(np.uint16).reshape(H, W)).save(root / "depth" / f"{i:04d}.png")
        frames.append({"color": f"color/{i:04d}.png", "depth": f"depth/{i:04d}.png",
                       "camera_to_world": T.tolist()})
    (root / "camera.json").write_text(json.dumps(
        {"intrinsics": {"fx": F, "fy": F, "cx": W / 2, "cy": H / 2}, "depth_scale": 1000, "frames": frames}))
    return root


@pytest.fixture(scope="module")
def sequence(tmp_path_factory):
    return _write_sequence(tmp_path_factory.mktemp("rgbd") / "scan")


def test_tsdf_reconstructs_room_geometry_and_colour(sequence):
    mesh, report = reconstruct_mesh(str(sequence), {"voxel_size": 0.04})
    v = np.asarray(mesh.vertices); c = np.asarray(mesh.vertex_colors)
    assert report["frames_integrated"] == report["frames_total"] == 20
    assert len(mesh.triangles) > 1000
    assert abs(np.percentile(v[:, 2], 2)) < 0.08                       # floor at z = 0
    top = (np.abs(v[:, 0]) < 0.2) & (np.abs(v[:, 1]) < 0.2) & (np.abs(v[:, 2] - BOX_TOP) < 0.08)
    assert top.sum() > 5                                                # box top surface
    assert (c[top][:, 0] > 0.6).mean() > 0.8 and (c[top][:, 1] < 0.3).mean() > 0.8   # red


def test_rgbd_tsdf_operator_hands_a_mesh_to_the_pointcloud_pipeline(sequence, tmp_path):
    from omnisg.operators.rgbd_ingest import rgbd_tsdf
    ctx = PipelineContext(modality="rgbd", source_file=str(sequence / "camera.json"),
                          config={"rgbd": {"tsdf": {"voxel_size": 0.05, "frame_stride": 2}},
                                  "pointcloud": {"artifact_dir": str(tmp_path / "out"),
                                                 "max_points": 10, "densify_points": 0}})
    ctx = rgbd_tsdf(ctx)
    data = ctx.state["pc"]
    assert data["faces"] is not None and len(data["faces"]) > 100
    assert len(data["points"]) == data["n_base"]                       # max_points never thins the mesh
    assert ctx.source_file.endswith("tsdf/tsdf_mesh.ply")
    assert ctx.state["rgbd_source"].endswith("camera.json")
    report = json.loads((tmp_path / "out" / "tsdf" / "tsdf_report.json").read_text())
    assert report["frame_indices"] == list(range(0, 20, 2))


def test_reconstructed_mesh_drives_mainline_view_selection(sequence, tmp_path):
    """pc_render_views with the frozen triple-round selection needs faces; the TSDF mesh provides them."""
    from omnisg.operators.pc_ingest import pc_render_views
    from omnisg.operators.rgbd_ingest import rgbd_tsdf
    pc_cfg = {"artifact_dir": str(tmp_path / "out"), "pipeline_mode": "node_first", "renderer": "legacy",
              "max_points": 4_000_000, "densify_points": 0, "render_size": 128,
              "global_discovery_view_selection": {
                  "method": "triple_round", "extra_round1_views": ["ceiling_up", "top_down"], "top_k": 4,
                  "grid_spacing_m": 0.5, "camera_heights_m": [1.2, 1.6], "min_surface_clearance_m": 0.15,
                  "azimuth_step_deg": 45, "elevation_angles_deg": [-20, 0, 20], "max_candidates": 200,
                  "surface_samples": 5000, "random_seed": 42, "up_axis": "z", "units": "meters",
                  "analysis_resolution": 64,
                  "quality": {"min_pixels_per_square_meter": 1000, "target_pixels_per_square_meter": 10000,
                              "normal_mode": "two_sided"}}}
    ctx = PipelineContext(modality="rgbd", source_file=str(sequence / "camera.json"),
                          config={"rgbd": {"tsdf": {"voxel_size": 0.05}}, "pointcloud": pc_cfg})
    ctx = pc_render_views(rgbd_tsdf(ctx))
    roles = [v.get("discovery_role") for v in ctx.state["views"]]
    assert roles.count("overview") == 4 and roles.count("detail") >= 1
    assert all((v["index_map"] >= 0).any() for v in ctx.state["views"])


def test_planner_routes_rgbd_modes():
    first = [s["op"] for s in planner.plan("rgbd", pipeline_mode="node_first")]
    main = [s["op"] for s in planner.plan("pointcloud", pipeline_mode="node_first")]
    assert first[0] == "rgbd_tsdf" and first[1:] == main[1:]
    assert planner.plan("rgbd")[0]["op"] == "rgbd_load"
    assert planner.plan("rgbd", pipeline_mode="original")[0]["op"] == "rgbd_load"
    with pytest.raises(ValueError):
        planner.plan("rgbd", pipeline_mode="direct")


def test_original_rgbd_route_still_loads(sequence):
    from omnisg.vision.rgbd import load_rgbd
    data = load_rgbd(str(sequence), {"max_frames": 4, "max_points": 5000})
    assert len(data["points"]) == 5000 and len(data["rgbd_frames"]) == 4 and data["faces"] is None


def test_frame_selection_and_settings():
    assert select_frames(10, 1, None) == list(range(10))
    assert select_frames(10, 3, None) == [0, 3, 6, 9]
    assert select_frames(100, 1, 5) == [0, 25, 50, 74, 99]
    assert tsdf_settings({"voxel_size": 0.01})["sdf_trunc"] == pytest.approx(0.04)
    for bad in ({"voxel_size": 0}, {"voxel_size": 0.02, "sdf_trunc": 0.01}, {"frame_stride": 0},
                {"min_depth": 6.0}):
        with pytest.raises(ValueError):
            tsdf_settings(bad)
