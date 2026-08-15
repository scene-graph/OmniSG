"""M2 阶段A tests: rel_dedup rules + mock image end-to-end."""
import pytest

from omnisg import parse
from omnisg.core.context import PipelineContext
from omnisg.operators.rel_dedup import rel_dedup


def _dedup(relations):
    ctx = PipelineContext(modality="image", model="mock")
    ctx.state["raw_parse"] = {"entities": [], "relations": relations}
    return rel_dedup(ctx).state["raw_parse"]["relations"]


def test_dedup_synonym_merge():
    kept = _dedup([
        {"subject": "a", "predicate": "holding", "object": "b"},
        {"subject": "a", "predicate": "is holding", "object": "b"},
        {"subject": "a", "predicate": "holds", "object": "b"},
    ])
    assert len(kept) == 1
    assert kept[0]["predicate"] == "holding"


def test_dedup_inverse_pair():
    kept = _dedup([
        {"subject": "a", "predicate": "left of", "object": "b"},
        {"subject": "b", "predicate": "right of", "object": "a"},
    ])
    assert len(kept) == 1
    assert kept[0] == {"subject": "a", "predicate": "left of", "object": "b"}


def test_dedup_symmetric_predicate():
    kept = _dedup([
        {"subject": "a", "predicate": "next to", "object": "b"},
        {"subject": "b", "predicate": "beside", "object": "a"},  # beside → next to，对称重复
    ])
    assert len(kept) == 1


def test_dedup_keeps_distinct_relations():
    kept = _dedup([
        {"subject": "a", "predicate": "holding", "object": "b"},
        {"subject": "a", "predicate": "looking at", "object": "c"},
        {"subject": "c", "predicate": "under", "object": "d"},
    ])
    assert len(kept) == 3


def test_dedup_drops_self_loop_and_empty():
    kept = _dedup([
        {"subject": "a", "predicate": "next to", "object": "a"},
        {"subject": "", "predicate": "on", "object": "b"},
    ])
    assert kept == []


@pytest.fixture
def demo_image(tmp_path):
    from PIL import Image

    path = tmp_path / "demo.png"
    Image.new("RGB", (640, 480), (240, 240, 235)).save(path)
    return str(path)


def test_parse_image_batch_grounding_mode(demo_image):
    """config grounding_batch: true → 一次调用 batch 定位，结果结构不变。"""
    graph = parse(demo_image, model="mock", config={"grounding_batch": True})
    assert len(graph.nodes) == 4
    assert all(n.grounding is not None for n in graph.nodes)


def test_parse_image_batch_refine_mode(demo_image):
    """config refine_batch: true → 整图一次调用精化，结果与逐 pair 模式一致（mock 下）。"""
    graph = parse(demo_image, model="mock", config={"refine_batch": True})
    assert sorted(e.predicate for e in graph.edges) == \
        ["holding up", "sitting beside", "towering behind"]
    assert all(n.raw_label for n in graph.nodes)


def test_parse_image_mock_end_to_end(demo_image):
    graph = parse(demo_image, model="mock", config={})  # 隔离全局 config
    assert graph.meta.modality == "image"
    assert graph.meta.pipeline == ["vlm_triplet", "rel_dedup", "vlm_box_ground", "rel_refine"]
    assert len(graph.nodes) == 4  # mock 场景: girl / dog / ball / tree
    # 所有节点都有像素 bbox，且在图像范围内
    for node in graph.nodes:
        assert node.grounding is not None and node.grounding.type == "image_region"
        x, y, w, h = node.grounding.bbox
        assert 0 <= x <= 640 and 0 <= y <= 480 and w > 0 and h > 0
        assert x + w <= 640 + 1e-6 and y + h <= 480 + 1e-6
    # mock 给了 5 条候选关系，其中同义重复 1 条、对称重复 1 条 → 去冗余后 3 条
    assert len(graph.edges) == 3
    # rel_refine：笼统谓词被视觉精化替换
    predicates = sorted(e.predicate for e in graph.edges)
    assert predicates == ["holding up", "sitting beside", "towering behind"]
    # rel_refine：每个节点获得细粒度 raw_label，label 保持粗类别
    girl = next(n for n in graph.nodes if n.label == "girl")
    assert girl.raw_label == "little girl in red coat"
    assert all(n.raw_label for n in graph.nodes)


def test_sam3_cascade_multi_instance_disambiguation(demo_image, monkeypatch):
    """回归：同 label 多实体消歧时实例 dict 含 numpy mask，
    此前 pool_insts.remove(best) 触发数组真值歧义 ValueError。"""
    import numpy as np

    from omnisg.core.context import PipelineContext
    from omnisg.operators.image_ground import sam3_cascade
    from omnisg.vision import sam3_backend

    def fake_segment_concept(image_path, concept, **kwargs):
        # 两个同概念实例，box 分别贴近 mock 场景中 girl / dog 的 VLM 粗框
        insts = []
        for x0, y0, x1, y1 in [(217, 115, 358, 413), (377, 269, 512, 422)]:
            mask = np.zeros((480, 640), dtype=bool)
            mask[int(y0):int(y1), int(x0):int(x1)] = True
            insts.append({"mask": mask, "box": [x0, y0, x1, y1], "score": 0.9})
        return insts

    monkeypatch.setattr(sam3_backend, "segment_concept", fake_segment_concept)
    ctx = PipelineContext(modality="image", source_file=demo_image, model="mock")
    # girl 与 dog 共享同一 label → 走多实例 VLM IoU 消歧路径
    ctx.state["raw_parse"] = {
        "entities": [
            {"name": "girl", "label": "animal", "attributes": []},
            {"name": "dog", "label": "animal", "attributes": []},
        ],
        "relations": [{"subject": "girl", "predicate": "next to", "object": "dog"}],
    }
    ctx.config = {}
    ctx = sam3_cascade(ctx)  # 修复前此处抛 ValueError
    assert len(ctx.graph.nodes) == 2
    assert all(n.grounding and n.grounding.mask_rle for n in ctx.graph.nodes)
    # 消歧正确：girl 分到左侧实例、dog 分到右侧实例
    assert ctx.graph.nodes[0].grounding.bbox[0] < ctx.graph.nodes[1].grounding.bbox[0]
