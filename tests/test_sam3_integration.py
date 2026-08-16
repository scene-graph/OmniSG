"""SAM3 cascade grounding integration tests (need real weights, skipped by default).

Enable: after downloading the facebook/sam3 weights, run
    OMNISG_SAM3_TEST=1 pytest tests/test_sam3_integration.py -v
"""
import os

import pytest

requires_sam3 = pytest.mark.skipif(
    not os.environ.get("OMNISG_SAM3_TEST"),
    reason="requires real SAM3 weights: set OMNISG_SAM3_TEST=1 to enable",
)


@requires_sam3
def test_sam3_cascade_on_example_image():
    from omnisg import parse
    from omnisg.vision.rle import decode_mask

    image = "examples/images/dog-park.jpg"  # picsum id/237: a black puppy
    graph = parse(
        image,
        model="mock",  # triplet/refinement still use mock; grounding uses real SAM3
        config={"operators": {"image": {"ground": "sam3_cascade"}}},
    )
    assert graph.meta.pipeline[2] == "sam3_cascade"
    masked = [n for n in graph.nodes if n.grounding and n.grounding.mask_rle]
    assert masked, "at least one node should get a SAM3 mask (mock scene has dog, image contains a dog)"
    for node in masked:
        mask = decode_mask(node.grounding.mask_rle)
        assert mask.any()
        x, y, w, h = node.grounding.bbox
        assert w > 0 and h > 0
