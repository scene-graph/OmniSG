"""M4 阶段B tests：精确视频 pipeline（逐帧 SG → 身份关联 → 时序聚合 → span 校准）。

mock 逐帧脚本（llm/client.py _MOCK_FRAME_SCRIPT）：girl/dog/ball/tree，
holding(f2,f4)+carrying(f3) 供仲裁统一，throwing(f5)→chasing(f6-7) 为真实
关系变化，beside(f2) 供帧内同义归一化。
"""
import numpy as np
import pytest

from omnisg import parse

VIDEO_PIPELINE = ["video_keyframes", "per_frame_sg", "track_associate",
                  "temporal_aggregate", "span_recalibrate"]


@pytest.fixture
def demo_video(tmp_path):
    import cv2

    path = str(tmp_path / "demo.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (320, 240))
    for i in range(32):  # 4 秒 @ 8fps，帧间有变化
        frame = np.full((240, 320, 3), 220, dtype=np.uint8)
        cv2.circle(frame, (40 + i * 8, 120), 20, (60, 90, 200), -1)
        writer.write(frame)
    writer.release()
    return path


def test_parse_video_mock_end_to_end(demo_video):
    graph = parse(demo_video, model="mock", config={})
    assert graph.meta.modality == "video"
    assert graph.meta.pipeline == VIDEO_PIPELINE

    # 身份关联：4 个对象各成一个 node（跨帧不重复建节点）
    assert sorted(n.label for n in graph.nodes) == ["ball", "dog", "girl", "tree"]

    # 时序聚合：behind / next to / holding(统一 carrying) / throwing / chasing
    preds = sorted(e.predicate for e in graph.edges)
    assert preds == ["behind", "chasing", "holding", "next to", "throwing"]
    assert "carrying" not in preds  # 仲裁：carrying 与 holding 统一为 holding

    # 每条边带时间区间，且 t0 <= t1，落在视频时长内
    tr = {e.predicate: e.time_range for e in graph.edges}
    for t0, t1 in tr.values():
        assert 0 <= t0 <= t1 <= 4.5
    # 时序性：holding 覆盖 f2-f4（含被统一的 f3），早于 throwing，早于 chasing
    assert tr["holding"][0] < tr["throwing"][0] < tr["chasing"][0]
    assert tr["holding"][1] <= tr["throwing"][0] + 0.01
    # chasing 观测到最后一个关键帧 → 区间延展到片尾
    assert tr["chasing"][1] >= 3.5

    # grounding：video_track；track 至少覆盖检测帧
    by_label = {n.label: n for n in graph.nodes}
    for node in graph.nodes:
        assert node.grounding is not None
        assert node.grounding.type == "video_track"
        assert len(node.grounding.track) >= 1
        first = node.grounding.track[0]
        assert first.bbox is not None
        assert first.time is not None
    # 入场时序：ball 首次出现于 f2 关键帧，不早于 girl（f0）
    assert (by_label["ball"].grounding.time_range[0]
            >= by_label["girl"].grounding.time_range[0])


def test_temporal_aggregate_gap_bridging_and_split():
    from omnisg.core.context import PipelineContext
    from omnisg.operators.video_temporal import temporal_aggregate

    kfs = [{"index": i, "time": float(i), "path": f"kf_{i}.jpg"} for i in range(5)]
    ctx = PipelineContext(modality="video", model="mock")
    ctx.state["video_info"] = {"duration": 5.0}
    ctx.state["keyframes"] = kfs
    # pair (1,2)：holding 在 f0、f2 出现、f1 缺失（VLM 漏检）→ 桥接为一段；
    # f4 出现 near（f3 无观测，无相邻边界 → 不触发仲裁）→ 独立一段
    ctx.state["frame_graphs"] = [
        {"kf": kfs[0], "entities": [], "relations": [
            {"subject": "a", "predicate": "holding", "object": "b"}]},
        {"kf": kfs[1], "entities": [], "relations": []},
        {"kf": kfs[2], "entities": [], "relations": [
            {"subject": "a", "predicate": "holding", "object": "b"}]},
        {"kf": kfs[3], "entities": [], "relations": []},
        {"kf": kfs[4], "entities": [], "relations": [
            {"subject": "a", "predicate": "near", "object": "b"}]},
    ]
    ctx.state["entity_assign"] = {(i, "a"): 1 for i in range(5)} | \
                                 {(i, "b"): 2 for i in range(5)}
    ctx.state["tracks"] = [
        {"uid": 1, "name": "a", "track": []}, {"uid": 2, "name": "b", "track": []}]
    ctx.config = {}
    ctx = temporal_aggregate(ctx)
    edges = ctx.state["temporal_edges"]
    holding = [e for e in edges if e["predicate"] == "holding"]
    assert len(holding) == 1  # f0-f2 桥接成一段，未碎裂
    assert holding[0]["time_range"] == [0.0, 3.0]  # 右端延展到 f3
    assert holding[0]["confidence"] == pytest.approx(2 / 3, abs=0.01)  # support 2/3
    near = [e for e in edges if e["predicate"] == "near"]
    assert len(near) == 1
    assert near[0]["time_range"] == [4.0, 5.0]  # 末帧 → 片尾


def test_temporal_aggregate_arbitration_unifies_predicates(tmp_path):
    from omnisg.core.context import PipelineContext
    from omnisg.operators.video_temporal import temporal_aggregate
    from PIL import Image

    # mock 仲裁需要真实图像文件（chat_json 带 images）
    paths = []
    for i in range(3):
        p = str(tmp_path / f"kf_{i}.jpg")
        Image.new("RGB", (32, 32)).save(p)
        paths.append(p)
    kfs = [{"index": i, "time": float(i), "path": paths[i]} for i in range(3)]
    ctx = PipelineContext(modality="video", model="mock")
    ctx.state["video_info"] = {"duration": 3.0}
    ctx.state["keyframes"] = kfs
    ctx.state["frame_graphs"] = [
        {"kf": kfs[0], "entities": [], "relations": [
            {"subject": "a", "predicate": "holding", "object": "b"}]},
        {"kf": kfs[1], "entities": [], "relations": [
            {"subject": "a", "predicate": "carrying", "object": "b"}]},
        {"kf": kfs[2], "entities": [], "relations": [
            {"subject": "a", "predicate": "holding", "object": "b"}]},
    ]
    ctx.state["entity_assign"] = {(i, "a"): 1 for i in range(3)} | \
                                 {(i, "b"): 2 for i in range(3)}
    ctx.state["tracks"] = [
        {"uid": 1, "name": "a", "track": []}, {"uid": 2, "name": "b", "track": []}]
    ctx.config = {}
    ctx = temporal_aggregate(ctx)
    edges = ctx.state["temporal_edges"]
    assert [e["predicate"] for e in edges] == ["holding"]  # 统一为一条连续边
    assert edges[0]["time_range"] == [0.0, 3.0]
    assert edges[0]["confidence"] == 1.0  # 三帧全部支持


def test_span_recalibrate_clamps_edges_to_visibility():
    from collections import Counter

    from omnisg.core.context import PipelineContext
    from omnisg.operators.video_temporal import span_recalibrate

    ctx = PipelineContext(modality="video", model="mock")
    ctx.state["video_info"] = {"duration": 10.0}
    ctx.state["tracks"] = [
        {"uid": 1, "name": "a", "labels": Counter(["person"]), "attributes": [],
         "track": [{"frame": f, "time": float(f), "bbox": [0, 0, 10, 10],
                    "mask_rle": None} for f in range(2, 6)]},   # 可见 [2, 6]
        {"uid": 2, "name": "b", "labels": Counter(["ball"]), "attributes": [],
         "track": [{"frame": f, "time": float(f), "bbox": [5, 5, 10, 10],
                    "mask_rle": None} for f in range(0, 10)]},  # 可见 [0, 10]
    ]
    ctx.state["temporal_edges"] = [
        {"subject": 1, "object": 2, "predicate": "holding",
         "time_range": [0.0, 10.0], "confidence": 1.0}]
    ctx.config = {}
    ctx = span_recalibrate(ctx)
    g = ctx.graph
    assert [n.label for n in g.nodes] == ["person", "ball"]
    assert g.nodes[0].grounding.time_range == [2.0, 6.0]
    # 边区间被 subject 可见性收紧：[0,10] → [2,6]
    assert g.edges[0].time_range == [2.0, 6.0]
    assert "tightened" in ctx.state["_last_summary"]


def test_sparse_associate_matches_by_name_and_iou():
    from omnisg.core.context import PipelineContext
    from omnisg.operators.video_track import track_associate

    kfs = [{"index": i, "time": float(i), "frame": i * 8, "path": f"kf_{i}.jpg"}
           for i in range(3)]
    ctx = PipelineContext(modality="video", model="mock", source_file="x.mp4")
    ctx.state["video_info"] = {"duration": 3.0, "width": 320, "height": 240}
    ctx.state["keyframes"] = kfs
    box_a = [10.0, 10.0, 50.0, 50.0]
    ctx.state["frame_graphs"] = [
        {"kf": kfs[0], "entities": [
            {"name": "girl", "label": "girl", "attributes": [], "box": box_a}],
         "relations": []},
        # 同名 → 直接对上（IoU 不参与）
        {"kf": kfs[1], "entities": [
            {"name": "girl", "label": "girl", "attributes": ["young"],
             "box": [15.0, 12.0, 50.0, 50.0]}], "relations": []},
        # 改名但同 label + 高 IoU → 仍归并到同一 node
        {"kf": kfs[2], "entities": [
            {"name": "girl1", "label": "girl", "attributes": [],
             "box": [16.0, 13.0, 50.0, 50.0]}], "relations": []},
    ]
    ctx.config = {"video": {"no_propagation": True}}  # 强制稀疏路径
    ctx = track_associate(ctx)
    nodes = ctx.state["tracks"]
    assert len(nodes) == 1  # 三帧观测归并为一个对象
    assert len(nodes[0]["track"]) == 3
    assert "young" in nodes[0]["attributes"]
    assert ctx.state["track_mode"] == "sparse"
