"""SAM 2.1 本地推理后端（box-prompt 精细分割）。

SAM2 没有 text prompt 能力，只接受点/框提示 —— 因此它在 pipeline 中的用法是
`sam2_box_ground` 级联：VLM 逐实体定位出粗框 → SAM2 以框为提示输出精细 mask。
transformers 集成（Sam2Model），Mac MPS / CUDA / CPU 均可。

权重：omnisg models download sam2 → checkpoints/sam2/
"""
from __future__ import annotations

import os
import threading
from typing import Optional

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

SAM2_MODEL_ID = "facebook/sam2.1-hiera-large"
SAM2_LOCAL_DIR = "checkpoints/sam2"

_LOCK = threading.Lock()
_STATE: dict = {}


def _model_source(checkpoint_dir: Optional[str] = None) -> str:
    from pathlib import Path

    local = Path(checkpoint_dir or SAM2_LOCAL_DIR)
    if (local / "config.json").exists():
        return str(local)
    return SAM2_MODEL_ID


def pick_device(preference: str = "auto") -> str:
    import torch

    if preference and preference != "auto":
        return preference
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _load(device: str, checkpoint_dir: Optional[str] = None):
    with _LOCK:
        if _STATE.get("device") == device and "model" in _STATE:
            return _STATE["model"], _STATE["processor"]
        try:
            from transformers import Sam2Model, Sam2Processor
        except ImportError as exc:
            raise RuntimeError(
                "sam2_box_ground needs local inference deps: pip install 'omnisg[image]'"
            ) from exc
        source = _model_source(checkpoint_dir)
        model = Sam2Model.from_pretrained(source).to(device).eval()
        processor = Sam2Processor.from_pretrained(source)
        _STATE.update({"model": model, "processor": processor, "device": device})
        return model, processor


def segment_points(image_path: str, points: list[tuple[float, float]], *,
                   area_priors: Optional[list[Optional[float]]] = None,
                   device: str = "auto",
                   checkpoint_dir: Optional[str] = None) -> list[Optional["object"]]:
    """每个目标一个正向点提示，一次前向分割全部目标。

    点提示不像框那样限定物体范围——VLM 粗框常截不全物体，用框心作点让
    SAM2 自行决定完整 extent。

    multimask 候选选择：单点提示存在"子部件/部件/整体"粒度歧义，argmax(score)
    在森林/天空等大面积区域会偏选小碎片。给出 `area_priors`（如 VLM 粗框面积，
    仅作尺度先验、不约束范围）时，选面积与先验最接近（对数尺度）的候选，
    同距离取 score 高者；无先验时退回 argmax(score)。
    """
    if not points:
        return []
    import math

    import numpy as np
    import torch
    from PIL import Image

    dev = pick_device(device)
    model, processor = _load(dev, checkpoint_dir)
    image = Image.open(image_path).convert("RGB")

    input_points = [[[list(p)] for p in points]]        # [1, N objs, 1 pt, 2]
    input_labels = [[[1] for _ in points]]              # [1, N objs, 1 pt]
    inputs = processor(images=image, input_points=input_points,
                       input_labels=input_labels, return_tensors="pt").to(dev)
    with torch.no_grad():
        outputs = model(**inputs, multimask_output=True)
    masks = processor.post_process_masks(
        outputs.pred_masks.cpu(), inputs["original_sizes"].cpu())[0]  # [N, 3, H, W]
    scores = outputs.iou_scores.detach().cpu()  # [1, N, 3]

    results: list[Optional[np.ndarray]] = []
    for i in range(masks.shape[0]):
        candidates = []
        for c in range(masks.shape[1]):
            mask = masks[i, c].numpy().astype(bool)
            area = int(mask.sum())
            if area > 0:
                candidates.append((mask, float(scores[0, i, c]), area))
        if not candidates:
            results.append(None)
            continue
        prior = (area_priors[i] if area_priors and i < len(area_priors) else None)
        if prior and prior > 0:
            best = min(candidates,
                       key=lambda cand: (abs(math.log(cand[2] / prior)), -cand[1]))
        else:
            best = max(candidates, key=lambda cand: cand[1])
        results.append(best[0])
    return results


def segment_boxes(image_path: str, boxes_xyxy: list[list[float]], *,
                  device: str = "auto",
                  checkpoint_dir: Optional[str] = None) -> list[Optional["object"]]:
    """对一张图的多个 box 提示做一次前向，返回与 boxes 对齐的 mask 列表。

    返回元素为 HxW bool ndarray；某个 box 分割失败（空 mask）时为 None。
    """
    if not boxes_xyxy:
        return []
    import numpy as np
    import torch
    from PIL import Image

    dev = pick_device(device)
    model, processor = _load(dev, checkpoint_dir)
    image = Image.open(image_path).convert("RGB")

    inputs = processor(images=image, input_boxes=[boxes_xyxy],
                       return_tensors="pt").to(dev)
    with torch.no_grad():
        outputs = model(**inputs, multimask_output=False)
    masks = processor.post_process_masks(
        outputs.pred_masks.cpu(), inputs["original_sizes"].cpu())[0]
    # masks: [num_boxes, 1, H, W]（multimask_output=False → 每框 1 个 mask）
    results: list[Optional[np.ndarray]] = []
    for i in range(masks.shape[0]):
        mask = masks[i, 0].numpy().astype(bool)
        results.append(mask if mask.any() else None)
    return results
