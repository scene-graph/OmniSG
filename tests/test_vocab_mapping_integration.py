"""The optional mapper is tested when omnisg_mapper is installed."""
from __future__ import annotations

import json

import pytest

pytest.importorskip("vocab_mapping")

from omnisg.vocab_mapping import map_prediction_file
from omnisg.cli import main


def test_maps_new_file_without_changing_original(tmp_path):
    source = tmp_path / "pred.json"
    output = tmp_path / "pred_mapped.json"
    vocab = tmp_path / "vocab.json"
    node_aliases = tmp_path / "node_aliases.json"
    relation_aliases = tmp_path / "relation_aliases.json"
    graph = {
        "meta": {"source_file": "gqa200/example.jpg", "model": "test"},
        "nodes": [
            {"id": "n0", "label": "puppy", "raw_label": "small puppy",
             "confidence": 0.8, "grounding": {"bbox": [1, 2, 3, 4]}},
            {"id": "n1", "label": "person", "confidence": 0.6},
        ],
        "edges": [{"id": "e0", "subject": "n0", "object": "n1",
                   "predicate": "beside", "confidence": 0.7}],
    }
    source.write_text(json.dumps([graph]), encoding="utf-8")
    vocab.write_text(json.dumps({
        "labels": ["dog", "person"] + [f"object_{i}" for i in range(198)],
        "predicates": ["near"] + [f"predicate_{i}" for i in range(99)],
    }), encoding="utf-8")
    node_aliases.write_text('{"puppy": "dog"}', encoding="utf-8")
    relation_aliases.write_text('{"beside": "near"}', encoding="utf-8")

    summary = map_prediction_file(
        source, output, vocab, node_aliases=node_aliases,
        relation_aliases=relation_aliases, cache_dir=tmp_path / "cache",
    )
    mapped = json.loads(output.read_text(encoding="utf-8"))[0]
    assert summary["mapping_count"] == 3
    assert summary["accepted_count"] == 3
    assert mapped["nodes"][0]["label"] == "dog"
    assert mapped["nodes"][0]["raw_label"] == "small puppy"
    assert mapped["nodes"][0]["grounding"] == graph["nodes"][0]["grounding"]
    assert mapped["edges"][0]["predicate"] == "near"
    assert mapped["edges"][0]["confidence"] == 0.7
    assert json.loads(source.read_text(encoding="utf-8")) == [graph]
    evidence = [json.loads(line) for line in output.with_suffix(".mappings.jsonl").read_text().splitlines()]
    assert len(evidence) == 3
    assert output.with_suffix(".run.json").exists()
    with pytest.raises(FileExistsError):
        map_prediction_file(source, output, vocab)

    cli_output = tmp_path / "pred_mapped_cli.json"
    assert main([
        "map-vocab", str(source), "--vocab", str(vocab),
        "--output", str(cli_output), "--node-aliases", str(node_aliases),
        "--relation-aliases", str(relation_aliases),
    ]) == 0
    assert json.loads(cli_output.read_text(encoding="utf-8"))[0]["nodes"][0]["label"] == "dog"
