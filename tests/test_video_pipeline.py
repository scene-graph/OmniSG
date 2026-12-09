"""M4 Stage B tests: exact video pipeline (per-frame SG -> identity association -> temporal aggregation -> span recalibration).

mock per-frame script (llm/client.py _MOCK_FRAME_SCRIPT): girl/dog/ball/tree,
holding(f2,f4)+carrying(f3) for arbitration unification, throwing(f5)->chasing(f6-7)
as a real relation change, beside(f2) for intra-frame synonym normalization.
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
    for i in range(32):  # 4 seconds @ 8fps, with inter-frame changes
        frame = np.full((240, 320, 3), 220, dtype=np.uint8)
        cv2.circle(frame, (40 + i * 8, 120), 20, (60, 90, 200), -1)
        writer.write(frame)
    writer.release()
    return path


def test_parse_video_mock_end_to_end(demo_video):
    graph = parse(demo_video, model="mock", config={})
    assert graph.meta.modality == "video"
    assert graph.meta.pipeline == VIDEO_PIPELINE

    # Identity association: 4 objects each become one node (no duplicate nodes across frames)
    assert sorted(n.label for n in graph.nodes) == ["ball", "dog", "girl", "tree"]

    # Temporal aggregation: behind / next to / holding (carrying unified) / throwing / chasing
    preds = sorted(e.predicate for e in graph.edges)
    assert preds == ["behind", "chasing", "holding", "next to", "throwing"]
    assert "carrying" not in preds  # arbitration: carrying and holding unified into holding

    # Every edge carries a time interval with t0 <= t1, within video duration
    tr = {e.predicate: e.time_range for e in graph.edges}
    for t0, t1 in tr.values():
        assert 0 <= t0 <= t1 <= 4.5
    # Temporal ordering: holding covers f2-f4 (incl. unified f3), before throwing, before chasing
    assert tr["holding"][0] < tr["throwing"][0] < tr["chasing"][0]
    assert tr["holding"][1] <= tr["throwing"][0] + 0.01
    # chasing observed up to the last keyframe -> interval extends to the end of the clip
    assert tr["chasing"][1] >= 3.5

    # grounding: video_track; track covers at least the detection frames
    by_label = {n.label: n for n in graph.nodes}
    for node in graph.nodes:
        assert node.grounding is not None
        assert node.grounding.type == "video_track"
        assert len(node.grounding.track) >= 1
        first = node.grounding.track[0]
        assert first.bbox is not None
        assert first.time is not None
    # Entry order: ball first appears at keyframe f2, no earlier than girl (f0)
    assert (by_label["ball"].grounding.time_range[0]
            >= by_label["girl"].grounding.time_range[0])


def test_temporal_aggregate_gap_bridging_and_split():
    from omnisg.core.context import PipelineContext
    from omnisg.operators.video_temporal import temporal_aggregate

    kfs = [{"index": i, "time": float(i), "path": f"kf_{i}.jpg"} for i in range(5)]
    ctx = PipelineContext(modality="video", model="mock")
    ctx.state["video_info"] = {"duration": 5.0}
    ctx.state["keyframes"] = kfs
    # pair (1,2): holding appears at f0 and f2, missing at f1 (VLM miss) -> bridged into one segment;
    # near appears at f4 (no observation at f3, no adjacent boundary -> no arbitration) -> its own segment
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
    assert len(holding) == 1  # f0-f2 bridged into one segment, not fragmented
    assert holding[0]["time_range"] == [0.0, 3.0]  # right end extended to f3
    assert holding[0]["confidence"] == pytest.approx(2 / 3, abs=0.01)  # support 2/3
    near = [e for e in edges if e["predicate"] == "near"]
    assert len(near) == 1
    assert near[0]["time_range"] == [4.0, 5.0]  # last frame -> end of clip


def test_temporal_aggregate_arbitration_unifies_predicates(tmp_path):
    from omnisg.core.context import PipelineContext
    from omnisg.operators.video_temporal import temporal_aggregate
    from PIL import Image

    # mock arbitration needs real image files (chat_json with images)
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
    assert [e["predicate"] for e in edges] == ["holding"]  # unified into one continuous edge
    assert edges[0]["time_range"] == [0.0, 3.0]
    assert edges[0]["confidence"] == 1.0  # supported by all three frames


def test_span_recalibrate_clamps_edges_to_visibility():
    from collections import Counter

    from omnisg.core.context import PipelineContext
    from omnisg.operators.video_temporal import span_recalibrate

    ctx = PipelineContext(modality="video", model="mock")
    ctx.state["video_info"] = {"duration": 10.0}
    ctx.state["tracks"] = [
        {"uid": 1, "name": "a", "labels": Counter(["person"]), "attributes": [],
         "track": [{"frame": f, "time": float(f), "bbox": [0, 0, 10, 10],
                    "mask_rle": None} for f in range(2, 6)]},   # visible [2, 6]
        {"uid": 2, "name": "b", "labels": Counter(["ball"]), "attributes": [],
         "track": [{"frame": f, "time": float(f), "bbox": [5, 5, 10, 10],
                    "mask_rle": None} for f in range(0, 10)]},  # visible [0, 10]
    ]
    ctx.state["temporal_edges"] = [
        {"subject": 1, "object": 2, "predicate": "holding",
         "time_range": [0.0, 10.0], "confidence": 1.0}]
    ctx.config = {}
    ctx = span_recalibrate(ctx)
    g = ctx.graph
    assert [n.label for n in g.nodes] == ["person", "ball"]
    assert g.nodes[0].grounding.time_range == [2.0, 6.0]
    # Edge interval tightened by subject visibility: [0,10] -> [2,6]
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
        # Same name -> matched directly (IoU not involved)
        {"kf": kfs[1], "entities": [
            {"name": "girl", "label": "girl", "attributes": ["young"],
             "box": [15.0, 12.0, 50.0, 50.0]}], "relations": []},
        # Renamed but same label + high IoU -> still merged into the same node
        {"kf": kfs[2], "entities": [
            {"name": "girl1", "label": "girl", "attributes": [],
             "box": [16.0, 13.0, 50.0, 50.0]}], "relations": []},
    ]
    ctx.config = {"video": {"no_propagation": True}}  # force the sparse path
    ctx = track_associate(ctx)
    nodes = ctx.state["tracks"]
    assert len(nodes) == 1  # three frame observations merged into one object
    assert len(nodes[0]["track"]) == 3
    assert "young" in nodes[0]["attributes"]
    assert ctx.state["track_mode"] == "sparse"
