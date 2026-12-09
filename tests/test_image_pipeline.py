"""M2 Stage A tests: rel_dedup rules + mock image end-to-end."""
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
        {"subject": "b", "predicate": "beside", "object": "a"},  # beside -> next to, symmetric duplicate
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
    """config grounding_batch: true -> single-call batch localization, result structure unchanged."""
    graph = parse(demo_image, model="mock", config={"grounding_batch": True})
    assert len(graph.nodes) == 4
    assert all(n.grounding is not None for n in graph.nodes)


def test_parse_image_batch_refine_mode(demo_image):
    """config refine_batch: true -> whole-image single-call refinement, results match per-pair mode (under mock)."""
    graph = parse(demo_image, model="mock", config={"refine_batch": True})
    assert sorted(e.predicate for e in graph.edges) == \
        ["holding up", "sitting beside", "towering behind"]
    assert all(n.raw_label for n in graph.nodes)


def test_parse_image_mock_end_to_end(demo_image):
    graph = parse(demo_image, model="mock", config={})  # isolate from global config
    assert graph.meta.modality == "image"
    assert graph.meta.pipeline == ["vlm_triplet", "rel_dedup", "vlm_box_ground", "rel_refine"]
    assert len(graph.nodes) == 4  # mock scene: girl / dog / ball / tree
    # Every node has a pixel bbox within image bounds
    for node in graph.nodes:
        assert node.grounding is not None and node.grounding.type == "image_region"
        x, y, w, h = node.grounding.bbox
        assert 0 <= x <= 640 and 0 <= y <= 480 and w > 0 and h > 0
        assert x + w <= 640 + 1e-6 and y + h <= 480 + 1e-6
    # mock provides 5 candidate relations: 1 synonym duplicate, 1 symmetric duplicate -> 3 after de-redundancy
    assert len(graph.edges) == 3
    # rel_refine: generic predicates replaced by visual refinement
    predicates = sorted(e.predicate for e in graph.edges)
    assert predicates == ["holding up", "sitting beside", "towering behind"]
    # rel_refine: each node gets a fine-grained raw_label, label keeps the coarse category
    girl = next(n for n in graph.nodes if n.label == "girl")
    assert girl.raw_label == "little girl in red coat"
    assert all(n.raw_label for n in graph.nodes)


def test_sam3_cascade_multi_instance_disambiguation(demo_image, monkeypatch):
    """Regression: during same-label multi-entity disambiguation the instance dicts contain numpy masks;
    previously pool_insts.remove(best) triggered an array-truth-value-ambiguity ValueError."""
    import numpy as np

    from omnisg.core.context import PipelineContext
    from omnisg.operators.image_ground import sam3_cascade
    from omnisg.vision import sam3_backend

    def fake_segment_concept(image_path, concept, **kwargs):
        # Two instances of the same concept; boxes closely match the VLM coarse boxes of girl / dog in the mock scene
        insts = []
        for x0, y0, x1, y1 in [(217, 115, 358, 413), (377, 269, 512, 422)]:
            mask = np.zeros((480, 640), dtype=bool)
            mask[int(y0):int(y1), int(x0):int(x1)] = True
            insts.append({"mask": mask, "box": [x0, y0, x1, y1], "score": 0.9})
        return insts

    monkeypatch.setattr(sam3_backend, "segment_concept", fake_segment_concept)
    ctx = PipelineContext(modality="image", source_file=demo_image, model="mock")
    # girl and dog share the same label -> takes the multi-instance VLM IoU disambiguation path
    ctx.state["raw_parse"] = {
        "entities": [
            {"name": "girl", "label": "animal", "attributes": []},
            {"name": "dog", "label": "animal", "attributes": []},
        ],
        "relations": [{"subject": "girl", "predicate": "next to", "object": "dog"}],
    }
    ctx.config = {}
    ctx = sam3_cascade(ctx)  # raised ValueError here before the fix
    assert len(ctx.graph.nodes) == 2
    assert all(n.grounding and n.grounding.mask_rle for n in ctx.graph.nodes)
    # Correct disambiguation: girl gets the left instance, dog gets the right instance
    assert ctx.graph.nodes[0].grounding.bbox[0] < ctx.graph.nodes[1].grounding.bbox[0]
