"""Optional adapter from OmniSG predictions to a fixed dataset vocabulary.

The mapping algorithm lives in the separately installable ``omnisg_mapper``
package.  This adapter supplies a run's vocabulary; it never reads test GT.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any


def map_prediction_file(
    input_path: str | Path,
    output_path: str | Path,
    vocab_path: str | Path,
    *,
    model_name: str = "sentence-transformers/all-mpnet-base-v2",
    device: str = "auto",
    node_threshold: float | None = None,
    relation_threshold: float | None = None,
    node_aliases: str | Path | None = None,
    relation_aliases: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Write mapped graphs, per-element evidence, and a run manifest.

    The input graph is never changed.  All output targets must be new files.
    Rejected mappings retain their original labels.
    """
    try:
        from vocab_mapping.decision import DecisionPolicy
        from vocab_mapping.embedding_backend import SentenceTransformerBackend
        from vocab_mapping.graph_adapter import load_scene_graphs, map_scene_graphs
        from vocab_mapping.io_utils import write_json, write_jsonl
        from vocab_mapping.mapper import TextVocabMapper
        from vocab_mapping.text_builder import TextBuilder
        from vocab_mapping.vocab_loader import load_aliases, load_vocabulary
    except ImportError as exc:
        raise RuntimeError(
            "OmniSG vocabulary mapping requires the sibling omnisg_mapper package "
            "and its dependencies; install with 'pip install -e ../omnisg_mapper'."
        ) from exc

    source = Path(input_path).resolve()
    output = Path(output_path).resolve()
    vocab_file = Path(vocab_path).resolve()
    evidence = output.with_suffix(".mappings.jsonl")
    manifest = output.with_suffix(".run.json")
    if source == output:
        raise ValueError("mapped output must differ from the original prediction file")
    for target in (output, evidence, manifest):
        if target.exists():
            raise FileExistsError(f"refusing to overwrite existing mapper output: {target}")
    if node_threshold is not None and not -1 <= node_threshold <= 1:
        raise ValueError("node threshold must be in [-1, 1]")
    if relation_threshold is not None and not -1 <= relation_threshold <= 1:
        raise ValueError("relation threshold must be in [-1, 1]")

    graphs = load_scene_graphs(source)
    nodes = load_vocabulary(vocab_file, key="labels")
    relations = load_vocabulary(vocab_file, key="predicates")
    if len(nodes.entries) != 200 or len(relations.entries) != 100:
        raise ValueError("GQA-200 mapping requires 200 object and 100 predicate labels")

    embedding = SentenceTransformerBackend(model_name, device=device)
    cache = Path(cache_dir).resolve() if cache_dir else output.parent / "mapper_cache"
    node_mapper = TextVocabMapper(
        item_type="node", vocabulary=nodes,
        aliases=load_aliases(node_aliases, nodes), backend=embedding,
        text_builder=TextBuilder(), decision_policy=DecisionPolicy(threshold=node_threshold),
        cache_dir=cache,
    )
    relation_mapper = TextVocabMapper(
        item_type="relation", vocabulary=relations,
        aliases=load_aliases(relation_aliases, relations), backend=embedding,
        text_builder=TextBuilder(relation_mode="predicate_only"),
        decision_policy=DecisionPolicy(threshold=relation_threshold),
        cache_dir=cache,
    )
    started = time.perf_counter()
    mapped, records = map_scene_graphs(graphs, node_mapper, relation_mapper)
    elapsed = time.perf_counter() - started
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, mapped)
    write_jsonl(evidence, records)
    summary: dict[str, Any] = {
        "input": str(source), "output": str(output), "vocabulary": str(vocab_file),
        "model": model_name, "device": device, "graph_count": len(mapped),
        "mapping_count": len(records), "accepted_count": sum(bool(r["accepted"]) for r in records),
        "node_threshold": node_threshold, "relation_threshold": relation_threshold,
        "node_aliases": str(Path(node_aliases).resolve()) if node_aliases else None,
        "relation_aliases": str(Path(relation_aliases).resolve()) if relation_aliases else None,
        "elapsed_seconds": elapsed,
    }
    write_json(manifest, summary)
    return summary
