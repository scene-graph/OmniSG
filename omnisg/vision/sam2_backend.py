"""SAM 2.1 local inference backend (box-prompt fine segmentation).

SAM2 has no text-prompt capability and only accepts point/box prompts — so its
role in the pipeline is the `sam2_box_ground` cascade: the VLM localizes a coarse
box per entity → SAM2 takes the box as a prompt and outputs a fine mask.
transformers integration (Sam2Model); works on Mac MPS / CUDA / CPU.

Weights: omnisg models download sam2 → checkpoints/sam2/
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
    """One positive point prompt per target; segment all targets in a single forward pass.

    Unlike boxes, point prompts do not constrain the object's extent — VLM coarse
    boxes often truncate the object, so we use the box center as a point and let
    SAM2 decide the full extent itself.

    Multimask candidate selection: a single point prompt is ambiguous across
    "sub-part / part / whole" granularities, and argmax(score) tends to pick small
    fragments in large regions like forest/sky. When `area_priors` is given (e.g.
    the VLM coarse-box area — a scale prior only, not an extent constraint), pick
    the candidate whose area is closest to the prior (log scale), breaking ties by
    higher score; without a prior, fall back to argmax(score).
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
    """Run one forward pass for multiple box prompts on one image; return masks aligned with boxes.

    Each element is an HxW bool ndarray; None where a box's segmentation failed (empty mask).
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
    # masks: [num_boxes, 1, H, W] (multimask_output=False → 1 mask per box)
    results: list[Optional[np.ndarray]] = []
    for i in range(masks.shape[0]):
        mask = masks[i, 0].numpy().astype(bool)
        results.append(mask if mask.any() else None)
    return results
