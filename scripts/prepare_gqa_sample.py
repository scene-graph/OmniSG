"""Sample GQA val to generate evaluation test data: gt.json + a controlled-perturbation pred.json.

Usage (from the project root):
    python scripts/prepare_gqa_sample.py [--n 30] [--seed 42]
Output:
    examples/eval/gqa_gt.json / examples/eval/gqa_pred.json (unified-schema arrays, aligned by index)

Perturbation model (simulates an imperfect parser, rates tunable):
    - 12% node misses (dropping their relations along with them)
    - 8%  node label errors (replaced with a random other label from the vocabulary)
    - bbox jitter of +/-15% per dimension
    - 25% relation misses; of the remaining relations 20% predicate errors; hit relations get confidence ~ U(0.55, 0.99)
    - an extra 15% ghost relations (random node pair + random predicate, low confidence)
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from omnisg.eval.converters import gqa_to_graphs  # noqa: E402


def perturb(graph, rng: random.Random, label_vocab: list[str], predicate_vocab: list[str]):
    g = copy.deepcopy(graph)
    # Node misses / label errors / bbox jitter
    kept_nodes = []
    for node in g.nodes:
        if len(g.nodes) > 1 and rng.random() < 0.12:
            continue  # miss
        if rng.random() < 0.08:
            node.label = rng.choice(label_vocab)
        if node.grounding and node.grounding.bbox:
            node.grounding.bbox = [
                max(0.0, round(v * (1 + rng.uniform(-0.15, 0.15)), 1))
                for v in node.grounding.bbox
            ]
        kept_nodes.append(node)
    g.nodes = kept_nodes
    ids = {n.id for n in g.nodes}
    # Relation misses / predicate errors / confidence
    kept_edges = []
    for edge in g.edges:
        if edge.subject not in ids or edge.object not in ids:
            continue
        if rng.random() < 0.25:
            continue  # miss
        if rng.random() < 0.20:
            edge.predicate = rng.choice(predicate_vocab)
        edge.confidence = round(rng.uniform(0.55, 0.99), 2)
        kept_edges.append(edge)
    # Ghost relations
    n_spurious = int(0.15 * len(kept_edges))
    node_ids = sorted(ids)
    for _ in range(n_spurious):
        if len(node_ids) < 2:
            break
        s, o = rng.sample(node_ids, 2)
        kept_edges.append(type(g.edges[0])(
            id="tmp", subject=s, predicate=rng.choice(predicate_vocab),
            object=o, confidence=round(rng.uniform(0.30, 0.70), 2),
        ) if g.edges else None)
    g.edges = [e for e in kept_edges if e is not None]
    for i, e in enumerate(g.edges):
        e.id = f"e{i}"
    g.meta.model = "perturbed-demo"
    return g


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="datasets/GQA/val_sceneGraphs.json")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="examples/eval")
    args = ap.parse_args()

    ids, graphs = gqa_to_graphs(args.source, sample=args.n, seed=args.seed)
    label_vocab = sorted({n.label for g in graphs for n in g.nodes})
    predicate_vocab = sorted({e.predicate for g in graphs for e in g.edges})
    rng = random.Random(args.seed)
    preds = [perturb(g, rng, label_vocab, predicate_vocab) for g in graphs]

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "gqa_gt.json").write_text(json.dumps(
        [g.model_dump(exclude_none=True) for g in graphs], ensure_ascii=False))
    (out / "gqa_pred.json").write_text(json.dumps(
        [g.model_dump(exclude_none=True) for g in preds], ensure_ascii=False))
    n_nodes = sum(len(g.nodes) for g in graphs)
    n_edges = sum(len(g.edges) for g in graphs)
    print(f"sampled {len(ids)} images: {n_nodes} nodes, {n_edges} edges → {out}/gqa_gt.json")
    print(f"perturbed pred: {sum(len(g.nodes) for g in preds)} nodes, "
          f"{sum(len(g.edges) for g in preds)} edges → {out}/gqa_pred.json")
    print("image ids:", ", ".join(ids[:8]), "…")


if __name__ == "__main__":
    main()
