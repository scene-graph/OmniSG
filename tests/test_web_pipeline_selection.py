"""Web dispatch and offline execution of selectable SG pipelines."""
import copy
import importlib
import io
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import HTTPException, UploadFile
from PIL import Image

from omnisg.core import planner

web = importlib.import_module("omnisg.server.app")


class InlineThread:
    def __init__(self, target, args, **kwargs):
        self.target, self.args = target, args

    def start(self):
        self.target(*self.args)


class EndpointClient:
    """Call synchronous route handlers directly, without an HTTP thread portal."""
    def post(self, path, *, files, data):
        name, content, *_ = files["file"]
        fields = dict(file=UploadFile(filename=name, file=io.BytesIO(content)),
                      model=None, ground=None, seg=None, example=None,
                      pipeline_mode=None, relation_backend=None, relation_model=None)
        fields.update(data)
        try:
            body = web.api_create_upload_job(**fields)
            return SimpleNamespace(status_code=202, json=lambda: body, text=str(body))
        except HTTPException as exc:
            return SimpleNamespace(status_code=exc.status_code, text=str(exc.detail))

    def get(self, path):
        job_id = path.split("/")[3]
        body = web.api_job_result(job_id) if path.endswith("/result") else web.api_job_status(job_id)
        return SimpleNamespace(json=lambda: body)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "_RESULTS_DIR", tmp_path)
    monkeypatch.setattr(web, "threading", SimpleNamespace(Thread=InlineThread))
    # Each request receives fresh settings, just like loading config.yaml.
    # (a config path, e.g. the 3D mainline config, is still loaded from disk)
    real_resolve = web.omnisg._resolve_config
    monkeypatch.setattr(web.omnisg, "_resolve_config",
                        lambda cfg: real_resolve(cfg) if isinstance(cfg, str) else (cfg if cfg is not None else {}))
    return EndpointClient()


def image_file():
    output = io.BytesIO()
    Image.new("RGB", (640, 480), "white").save(output, format="PNG")
    return {"file": ("input.png", output.getvalue(), "image/png")}


@pytest.mark.parametrize("mode,expected", [
    ("triplet_first", "vlm_triplet"),
    ("node_first", "node_first_discovery"),
])
def test_image_real_mock_pipeline(client, mode, expected):
    response = client.post("/api/jobs/upload", files=image_file(),
                           data={"model": "mock", "pipeline_mode": mode,
                                 "ground": "vlm_box_ground"})
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    status = client.get(f"/api/jobs/{job_id}").json()
    assert status["status"] == "done", status.get("error")
    assert status["pipeline_mode"] == mode
    assert any(s["op"] == expected for s in status["steps"])
    result = client.get(f"/api/jobs/{job_id}/result").json()
    assert result["graph"]["nodes"]
    assert result["graph"]["edges"]


@pytest.mark.parametrize("suffix,mode,ground,expected", [
    ("png", "node_first", "sam3_cascade", "node_first_discovery"),
    ("mp4", "node_first", "sam2", "per_frame_node_first"),
    ("mp4", "triplet_first", "vlm", "per_frame_sg"),
    ("ply", "node_first", None, "pc_node_first_views"),
    ("ply", "triplet_first", None, "pc_instance_seg"),
    ("zip", "node_first", None, "rgbd_tsdf"),
    ("zip", "triplet_first", None, "rgbd_load"),
])
def test_dispatch_preserves_ground_and_relations(client, monkeypatch, suffix, mode, ground, expected):
    captured = {}
    monkeypatch.setattr(web, "_run_job", lambda *args: captured.update(config=args[4], modality=args[2]))
    data = {"pipeline_mode": mode}
    if ground:
        data["ground"] = ground
    if mode == "node_first":
        data.update(relation_backend="vlm", relation_model="mock")
    response = client.post("/api/jobs/upload", files={"file": (f"input.{suffix}", b"input")}, data=data)
    assert response.status_code == 202, response.text
    cfg, modality = captured["config"], captured["modality"]
    steps = planner.plan(modality, pipeline_mode=cfg[modality]["pipeline_mode"])
    assert expected in [s["op"] for s in steps]
    if mode == "node_first" and modality not in ("pointcloud", "rgbd"):
        node = cfg["image"]["node_first"]
        assert node["edge_prediction"]["model"] == "mock"
        if modality == "image":
            assert node["sam3_grounding"]["enabled"] == (ground == "sam3_cascade")
            assert node["mask_backend"] == ("sam2" if ground == "sam2" else "none")
        else:  # video: keyframe SAM3/masks follow config (video.sam3_grounding), not the ground choice
            assert "sam3_grounding" not in node and "mask_backend" not in node
            assert cfg["video"]["ground"] == ground
    if mode == "node_first" and modality in ("pointcloud", "rgbd"):
        assert cfg["pointcloud"]["relationship_prediction"]["model"] == "mock"
        assert cfg["pointcloud"]["pipeline_mode"] == "node_first"   # 3D main-line settings
    if modality == "rgbd":
        main = [s["op"] for s in planner.plan("pointcloud", pipeline_mode="node_first")]
        if mode == "node_first":   # TSDF mesh then exactly the 3D main line, legacy (no-UV) renderer
            assert [s["op"] for s in steps][1:] == main[1:]
            assert cfg["pointcloud"]["renderer"] == "legacy"


@pytest.mark.parametrize("data", [
    {"pipeline_mode": "typo"},
    {"pipeline_mode": "node_first", "relation_backend": "typo"},
    {"pipeline_mode": "triplet_first", "relation_backend": "vlm"},
    {"pipeline_mode": "node_first", "relation_model": "missing-model"},
    {"pipeline_mode": "node_first", "relation_backend": "relate_anything", "relation_model": "mock"},
])
def test_invalid_options_rejected_before_execution(client, data):
    assert client.post("/api/jobs/upload", files=image_file(), data=data).status_code == 422


def test_sam2_masks_and_separate_relation_model(client, monkeypatch):
    from omnisg.operators import image_node_first as nf
    from omnisg.vision import sam2_backend

    observed = {"mask_calls": 0, "relation_models": []}
    def masks(path, boxes, **kwargs):
        observed["mask_calls"] += 1
        return [np.ones((480, 640), dtype=bool) for _ in boxes]
    monkeypatch.setattr(sam2_backend, "segment_boxes", masks)
    original_resolve = nf.resolve_model
    def resolve(name, registry=None):
        if name == "relation-test":
            entry = copy.deepcopy(original_resolve("mock", registry))
            entry["name"] = "relation-test"
            return entry
        return original_resolve(name, registry)
    monkeypatch.setattr(nf, "resolve_model", resolve)
    monkeypatch.setattr(web, "resolve_model", resolve)
    edge_one = nf._edge_one
    def edge(args):
        observed["relation_models"].append(args[1]["name"])
        return edge_one(args)
    monkeypatch.setattr(nf, "_edge_one", edge)
    response = client.post("/api/jobs/upload", files=image_file(), data={
        "model": "mock", "pipeline_mode": "node_first", "ground": "sam2_box_ground",
        "relation_backend": "vlm", "relation_model": "relation-test"})
    job_id = response.json()["job_id"]
    status = client.get(f"/api/jobs/{job_id}").json()
    assert status["status"] == "done", status.get("error")
    graph = client.get(f"/api/jobs/{job_id}/result").json()["graph"]
    assert observed["mask_calls"] == 1
    assert set(observed["relation_models"]) == {"relation-test"}
    assert all(n["grounding"].get("mask_rle") for n in graph["nodes"])
    assert graph["meta"]["model"] == "mock"


def test_relate_anything_backend_is_executed(client, monkeypatch):
    from omnisg.operators import image_relate_anything
    observed = []
    def predict(source, nodes, proposals, cfg):
        observed.append((nodes, proposals))
        return [], {"test": True}
    monkeypatch.setattr(image_relate_anything, "predict_relations", predict)
    response = client.post("/api/jobs/upload", files=image_file(), data={
        "model": "mock", "pipeline_mode": "node_first", "ground": "vlm_box_ground",
        "relation_backend": "relate_anything"})
    job_id = response.json()["job_id"]
    status = client.get(f"/api/jobs/{job_id}").json()
    assert status["status"] == "done", status.get("error")
    assert len(observed) == 1
    assert observed[0][0] and observed[0][1]


def test_video_node_first_vlm_ground_disables_keyframe_sam3(client, monkeypatch):
    captured = {}
    monkeypatch.setattr(web, "_run_job", lambda *args: captured.update(config=args[4]))
    response = client.post("/api/jobs/upload", files={"file": ("input.mp4", b"input")},
                           data={"pipeline_mode": "node_first", "ground": "vlm"})
    assert response.status_code == 202, response.text
    assert captured["config"]["video"]["sam3_grounding"]["enabled"] is False
    assert captured["config"]["video"]["ground"] == "vlm"


def test_3d_example_jobs_get_their_own_artifact_dir(client, monkeypatch, tmp_path):
    scene = tmp_path / "examples" / "abcd1234-scene"
    scene.mkdir(parents=True)
    (scene / web._SCAN_PLY).write_bytes(b"ply\n")
    monkeypatch.setitem(web._EXAMPLE_DIRS, "pointcloud", tmp_path / "examples")
    seen = []
    monkeypatch.setattr(web, "_run_job", lambda *args: seen.append((args[0], args[1], args[4])))
    for _ in range(2):
        body = web.api_create_upload_job(
            file=None, model=None, ground=None, seg=None, example="abcd1234.ply",
            pipeline_mode="triplet_first", relation_backend=None, relation_model=None)
        assert body["job_id"]
    (first_id, source, first), (second_id, _, second) = seen
    assert source == str(scene / web._SCAN_PLY)  # the example itself is referenced, not copied
    assert first["pointcloud"]["artifact_dir"] == str(tmp_path / first_id / "pointcloud")
    assert second["pointcloud"]["artifact_dir"] == str(tmp_path / second_id / "pointcloud")
