from itertools import permutations
from types import SimpleNamespace

from omnisg.operators import image_node_first as pipeline
from omnisg.operators.image_relation_batch import EDGE_BATCH_SYSTEM


def edge(subject, predicate, obj, confidence, edge_id):
    return {"id": edge_id, "subject": subject, "predicate": predicate,
            "object": obj, "confidence": confidence, "evidence": {"task_id": "pair"}}


def test_keep_multiple_predicates_in_one_direction():
    rows = [edge("a", "riding", "b", .95, "e1"),
            edge("a", "above", "b", .8, "e2"),
            edge("b", "ridden by", "a", .9, "e3")]
    kept, rejected = pipeline._single_direction_edges(rows)
    assert [e["predicate"] for e in kept] == ["riding", "above"]
    assert rejected[0]["edge_id"] == "e3"
    assert rejected[0]["kept_direction"] == {"subject": "a", "object": "b"}


def test_pairs_are_independent_and_ties_are_order_invariant():
    rows = [edge("b", "behind", "a", .9, "e1"),
            edge("a", "on", "b", .9, "e2"),
            edge("c", "holding", "b", .95, "e3")]
    for ordered in permutations(rows):
        kept, _ = pipeline._single_direction_edges(list(ordered))
        assert {e["id"] for e in kept} == {"e2", "e3"}
    assert pipeline._single_direction_edges([]) == ([], [])


def run_validation(monkeypatch, tmp_path, backend):
    nodes = {"nodes": [
        {"id": "a", "label": "person", "grounding": {
            "type": "image_region", "bbox": [0, 100, 10, 10]}},
        {"id": "b", "label": "horse", "grounding": {
            "type": "image_region", "bbox": [100, 0, 10, 10]}},
    ]}
    # The VLM returns one direction, but normalization reverses 'below'.
    # Enforce the direction constraint AFTER that normalization.
    results = {"backend": backend, "results": [{
        "status": "completed_positive", "task_id": "pair", "relations": [
            {"subject": "a", "object": "b", "predicate_raw": "below", "edge_confidence": .95},
            {"subject": "a", "object": "b", "predicate_raw": "left of", "edge_confidence": .8},
            {"subject": "b", "object": "a", "predicate_raw": "near", "edge_confidence": .7},
        ]}]}
    inputs = {"reconciled_nodes": nodes, "edge_results": results,
              "pair_proposals": [{"pair_id": "pair", "score": .5}]}
    captured = {}
    monkeypatch.setattr(pipeline, "_start", lambda *a: (None, tmp_path, 0, False))
    monkeypatch.setattr(pipeline, "_reuse", lambda *a: None)
    monkeypatch.setattr(pipeline, "_ensure", lambda ctx, key, path: inputs[key])
    monkeypatch.setattr(pipeline, "_write_stage", lambda *a: None)
    monkeypatch.setattr(pipeline, "_jsonl", lambda *a: None)
    monkeypatch.setattr(pipeline, "_atomic_json", lambda path, data: captured.update(summary=data))
    pipeline.node_first_edge_validation(SimpleNamespace())
    return captured["summary"]


def test_direction_enforced_after_normalization(monkeypatch, tmp_path):
    summary = run_validation(monkeypatch, tmp_path, "vlm")
    assert summary["output_edges"] == 1
    assert summary["direction_rejected_count"] == 2
    assert summary["geometry_rejected_count"] == 0


def test_relate_anything_validation_unchanged(monkeypatch, tmp_path):
    summary = run_validation(monkeypatch, tmp_path, "relate_anything")
    assert summary["output_edges"] == 3
    assert summary["direction_rejected_count"] == 0


def test_both_vlm_prompts_require_one_direction():
    for prompt in (EDGE_BATCH_SYSTEM, pipeline.EDGE_SYSTEM):
        assert "same subject and object" in prompt
        assert "Never also return relations in the reverse direction" in prompt
        assert "Multiple predicates are allowed" in prompt
