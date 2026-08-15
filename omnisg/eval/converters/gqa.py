"""GQA sceneGraphs → 统一 SceneGraph schema 转换器（OmniSG-Design.md §8.2）。

不同数据集统一评测的方式：各数据集写一个转换器把原始标注转成统一 schema，
评测器只认统一格式。GQA 原始格式：
  {image_id: {width, height, objects: {obj_id: {name, x, y, w, h,
      attributes: [...], relations: [{name, object: 目标obj_id}]}}}}
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from ...core.schema import Edge, ImageGrounding, Meta, Node, SceneGraph


def gqa_record_to_graph(image_id: str, record: dict) -> SceneGraph:
    objects = record.get("objects", {})
    id_map = {oid: f"n{i}" for i, oid in enumerate(objects)}
    nodes = [
        Node(
            id=id_map[oid],
            label=(obj.get("name") or "object").strip().lower(),
            attributes=[a for a in obj.get("attributes", []) if a],
            grounding=ImageGrounding(
                bbox=[float(obj["x"]), float(obj["y"]),
                      float(obj["w"]), float(obj["h"])]),
        )
        for oid, obj in objects.items()
    ]
    edges: list[Edge] = []
    for oid, obj in objects.items():
        for rel in obj.get("relations", []):
            target = rel.get("object")
            if target in id_map:
                edges.append(Edge(
                    id=f"e{len(edges)}",
                    subject=id_map[oid],
                    predicate=(rel.get("name") or "related to").strip().lower(),
                    object=id_map[target],
                ))
    return SceneGraph(
        meta=Meta(modality="image", source_file=f"gqa/{image_id}.jpg", model="gqa-gt"),
        nodes=nodes, edges=edges,
    )


def gqa_to_graphs(path: str, *, sample: Optional[int] = None,
                  seed: int = 42) -> tuple[list[str], list[SceneGraph]]:
    """加载 GQA sceneGraphs json；sample 给定时确定性采样。返回 (image_ids, graphs)。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = sorted(data)
    if sample and sample < len(ids):
        import random

        ids = sorted(random.Random(seed).sample(ids, sample))
    return ids, [gqa_record_to_graph(i, data[i]) for i in ids]
