"""SAM3 级联 grounding 集成测试（需真实权重，默认跳过）。

启用：facebook/sam3 权重下载完成后，运行
    OMNISG_SAM3_TEST=1 pytest tests/test_sam3_integration.py -v
"""
import os

import pytest

requires_sam3 = pytest.mark.skipif(
    not os.environ.get("OMNISG_SAM3_TEST"),
    reason="需要真实 SAM3 权重：设置 OMNISG_SAM3_TEST=1 启用",
)


@requires_sam3
def test_sam3_cascade_on_example_image():
    from omnisg import parse
    from omnisg.vision.rle import decode_mask

    image = "examples/images/dog-park.jpg"  # picsum id/237：一只黑色小狗
    graph = parse(
        image,
        model="mock",  # triplet/精化仍走 mock；grounding 走真实 SAM3
        config={"operators": {"image": {"ground": "sam3_cascade"}}},
    )
    assert graph.meta.pipeline[2] == "sam3_cascade"
    masked = [n for n in graph.nodes if n.grounding and n.grounding.mask_rle]
    assert masked, "至少应有一个节点获得 SAM3 mask（mock 场景含 dog，图中有狗）"
    for node in masked:
        mask = decode_mask(node.grounding.mask_rle)
        assert mask.any()
        x, y, w, h = node.grounding.bbox
        assert w > 0 and h > 0
