"""GQA-200 test annotations to OmniSG's unified SceneGraph schema."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Optional

from ...core.schema import Edge, ImageGrounding, Meta, Node, SceneGraph


_TEST_FIELDS = (
    "filenames_all",
    "img_info_all",
    "gt_boxes_all",
    "gt_classes_all",
    "relationships_all",
)


def _load_json(path: str) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return data


def gqa200_record_to_graph(
    index: int,
    data: dict,
    class_names: list[str],
    predicate_names: list[str],
) -> SceneGraph:
    """Convert one aligned GQA-200 test record into a SceneGraph."""
    filename = str(data["filenames_all"][index])
    image_id = Path(filename).stem
    boxes = data["gt_boxes_all"][index]
    class_ids = data["gt_classes_all"][index]
    relationships = data["relationships_all"][index]

    if len(boxes) != len(class_ids):
        raise ValueError(
            f"image {image_id}: {len(boxes)} boxes but {len(class_ids)} classes"
        )

    nodes: list[Node] = []
    for node_index, (box, class_id) in enumerate(zip(boxes, class_ids)):
        if len(box) != 4:
            raise ValueError(f"image {image_id}: invalid box {box!r}")
        class_id = int(class_id)
        if not 0 < class_id < len(class_names):
            raise ValueError(f"image {image_id}: invalid class id {class_id}")
        x1, y1, x2, y2 = map(float, box)
        nodes.append(
            Node(
                id=f"n{node_index}",
                label=str(class_names[class_id]).strip().lower(),
                attributes=[],
                grounding=ImageGrounding(
                    bbox=[x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]
                ),
            )
        )

    edges: list[Edge] = []
    for relationship in relationships:
        if len(relationship) != 3:
            raise ValueError(
                f"image {image_id}: invalid relationship {relationship!r}"
            )
        subject_index, object_index, predicate_id = map(int, relationship)
        if not 0 <= subject_index < len(nodes):
            raise ValueError(
                f"image {image_id}: invalid subject index {subject_index}"
            )
        if not 0 <= object_index < len(nodes):
            raise ValueError(f"image {image_id}: invalid object index {object_index}")
        if not 0 < predicate_id < len(predicate_names):
            raise ValueError(f"image {image_id}: invalid predicate id {predicate_id}")
        edges.append(
            Edge(
                id=f"e{len(edges)}",
                subject=f"n{subject_index}",
                predicate=str(predicate_names[predicate_id]).strip().lower(),
                object=f"n{object_index}",
            )
        )

    return SceneGraph(
        meta=Meta(
            modality="image",
            source_file=f"gqa200/{filename}",
            model="gqa200-gt",
        ),
        nodes=nodes,
        edges=edges,
    )


def gqa200_to_graphs(
    test_path: str,
    id_info_path: str,
    *,
    sample: Optional[int] = None,
    seed: int = 42,
) -> tuple[list[str], list[SceneGraph]]:
    """Load the standard GQA-200 test split and optionally sample it."""
    data = _load_json(test_path)
    id_info = _load_json(id_info_path)

    missing_fields = [field for field in _TEST_FIELDS if field not in data]
    if missing_fields:
        raise ValueError(f"GQA-200 test JSON is missing fields: {missing_fields}")

    record_count = len(data["filenames_all"])
    field_lengths = {field: len(data[field]) for field in _TEST_FIELDS}
    if any(length != record_count for length in field_lengths.values()):
        raise ValueError(f"unaligned GQA-200 fields: {field_lengths}")

    class_names = id_info.get("ind_to_classes")
    predicate_names = id_info.get("ind_to_predicates")
    if not isinstance(class_names, list) or len(class_names) != 201:
        raise ValueError("expected 201 GQA-200 class names including background")
    if not isinstance(predicate_names, list) or len(predicate_names) != 101:
        raise ValueError("expected 101 GQA-200 predicates including background")

    indices = list(range(record_count))
    if sample is not None:
        if sample <= 0:
            raise ValueError("sample must be positive")
        if sample < record_count:
            indices = sorted(random.Random(seed).sample(indices, sample))

    image_ids = [Path(str(data["filenames_all"][i])).stem for i in indices]
    graphs = [
        gqa200_record_to_graph(i, data, class_names, predicate_names)
        for i in indices
    ]
    return image_ids, graphs
