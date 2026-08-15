"""从 GQA val 采样生成评测测试数据：gt.json + 受控扰动的 pred.json。

用法（在项目根目录）:
    python scripts/prepare_gqa_sample.py [--n 30] [--seed 42]
输出:
    examples/eval/gqa_gt.json / examples/eval/gqa_pred.json（统一 schema 数组，按下标对齐）

扰动模型（模拟一个不完美的解析器，比率可调）:
    - 12% 节点漏检（连带其关系）
    - 8%  节点 label 错标（换成词表中随机其他 label）
    - bbox 每维 ±15% 抖动
    - 25% 关系漏检；剩余关系 20% 谓词错标；命中关系 confidence ~ U(0.55, 0.99)
    - 额外 15% 幽灵关系（随机节点对 + 随机谓词，低 confidence）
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
    # 节点漏检 / 错标 / bbox 抖动
    kept_nodes = []
    for node in g.nodes:
        if len(g.nodes) > 1 and rng.random() < 0.12:
            continue  # 漏检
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
    # 关系漏检 / 谓词错标 / confidence
    kept_edges = []
    for edge in g.edges:
        if edge.subject not in ids or edge.object not in ids:
            continue
        if rng.random() < 0.25:
            continue  # 漏检
        if rng.random() < 0.20:
            edge.predicate = rng.choice(predicate_vocab)
        edge.confidence = round(rng.uniform(0.55, 0.99), 2)
        kept_edges.append(edge)
    # 幽灵关系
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
