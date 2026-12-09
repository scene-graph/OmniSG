"""Unit and offline integration coverage for the node-first image route."""
import json
from pathlib import Path

import pytest
from PIL import Image

from omnisg import parse
from omnisg.core.context import PipelineContext
from omnisg.core.schema import Node
from omnisg.operators import image_node_first as node_first


@pytest.fixture
def demo_image(tmp_path):
    path = tmp_path / "node_first_demo.png"
    Image.new("RGB", (640, 480), (240, 240, 235)).save(path)
    return str(path)


def _context(image, run_dir):
    return PipelineContext(
        modality="image", source_file=image, model="mock",
        config={"image": {"node_first": {"run_dir": str(run_dir)}}},
    )


def test_bbox_normalization_and_invalid_values():
    assert node_first._bbox_from_response([100, 200, 500, 800], 640, 480) == [64.0, 96.0, 320.0, 384.0]
    assert node_first._bbox_from_response([400, 200, 100, 800], 640, 480) is None
    assert node_first._bbox_from_response([0, 0, 1001, 1000], 640, 480) is None
    assert node_first._bbox_from_response([0, 0, float("nan"), 1000], 640, 480) is None


def test_old_node_json_remains_readable():
    node = Node.model_validate({"id": "n0", "label": "person"})
    assert node.grounding is None
    assert node.grounding_status is None


def test_ungrounded_discovered_nodes_survive_reconciliation(demo_image, tmp_path, monkeypatch):
    ctx = _context(demo_image, tmp_path / "run")
    node_first.node_first_discovery(ctx)

    def fail_grounding(args):
        candidate = args[0]
        return {"temp_id": candidate["temp_id"], "bbox_xyxy": None,
                "grounding_confidence": None, "backend": "mock", "attempts": 1,
                "status": "ungrounded", "failure_reason": "not_located"}

    monkeypatch.setattr(node_first, "_ground_one", fail_grounding)
    node_first.node_first_grounding(ctx)
    node_first.node_first_reconciliation(ctx)

    nodes = ctx.state["reconciled_nodes"]["nodes"]
    assert len(nodes) == 4
    assert all(n["grounding"] is None for n in nodes)
    assert all(n["grounding_status"] == "ungrounded" for n in nodes)
    assert all(n["grounding_failure_reason"] == "not_located" for n in nodes)
    assert len(ctx.state["reconciled_nodes"]["lineage"]) == 4


def test_pair_proposal_applies_distance_rules_to_small_graph(demo_image, tmp_path):
    ctx = _context(demo_image, tmp_path / "run")
    node_first.node_first_discovery(ctx)
    node_first.node_first_grounding(ctx)
    node_first.node_first_reconciliation(ctx)
    node_first.node_first_pair_proposal(ctx)

    pairs = ctx.state["pair_proposals"]
    assert len(pairs) == 6
    assert sum(pair["selected"] for pair in pairs) == 5
    skipped = [pair for pair in pairs if not pair["selected"]]
    assert [(pair["node_a"], pair["node_b"]) for pair in skipped] == [("n002", "n004")]
    assert skipped[0]["selection_reasons"] == ["not_selected_by_pair_rules"]
    ids = [pair["pair_id"] for pair in pairs]
    assert len(ids) == len(set(ids))
    assert all(pair["node_a"] != pair["node_b"] for pair in pairs)


def test_mock_pipeline_and_resume_are_stable(demo_image, tmp_path):
    run_dir = tmp_path / "run"
    config = {"image": {"pipeline_mode": "node_first_pairwise",
                        "node_first": {"run_dir": str(run_dir),
                                       "edge_execution": {"max_workers": 2,
                                                          "max_in_flight": 2}}}}
    graph = parse(demo_image, model="mock", config=config)
    assert len(graph.nodes) == 4
    assert all(node.grounding_status == "grounded" for node in graph.nodes)
    assert len(graph.edges) == 3
    assert {edge.predicate for edge in graph.edges} == {"next to", "holding", "behind"}

    saved = json.loads((run_dir / "08_scene_graph.json").read_text())
    assert len(saved["data"]["nodes"]) == 4
    assert len(saved["data"]["edges"]) == 3
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["completed_stages"] == [
        "node_discovery", "grounding", "supplemental_discovery",
        "reconciliation", "pair_proposal",
        "pair_visualization", "edge_prediction", "edge_validation", "graph_assembly",
    ]

    resumed = parse(demo_image, model="mock", config=config)
    assert [edge.model_dump() for edge in resumed.edges] == [edge.model_dump() for edge in graph.edges]
    assert json.loads((run_dir / "edge_prediction_summary.json").read_text())["cache_hit_count"] == 1


def test_fine_naming_after_grounding_sets_raw_label_only(demo_image, tmp_path):
    run_dir = tmp_path / "run"
    config = {"image": {"pipeline_mode": "node_first_pairwise",
                        "node_first": {"run_dir": str(run_dir)}}}
    graph = parse(demo_image, model="mock", config=config)
    by_label = {n.label: n for n in graph.nodes}
    assert by_label["girl"].raw_label == "little girl in red coat"
    assert all(n.raw_label for n in graph.nodes)
    naming = json.loads((run_dir / "08a_fine_naming.json").read_text())
    assert naming["batches"] and all(Path(b["image"]).is_file() for b in naming["batches"])

    off = tmp_path / "off"
    config["image"]["node_first"] = {"run_dir": str(off), "fine_naming": {"enabled": False}}
    plain = parse(demo_image, model="mock", config=config)
    assert all(n.raw_label == n.label for n in plain.nodes)
    assert not (off / "08a_fine_naming.json").exists()
