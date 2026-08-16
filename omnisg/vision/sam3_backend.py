"""SAM3 local inference backend (M2 phase B).

Uses the Hugging Face transformers integration (pure PyTorch, works on Mac MPS);
the model lives as an in-process resident singleton. Device selection: config
`sam3.device: auto` (default) = cuda > mps > cpu.

Deps: pip install 'omnisg[image]'; weights: omnisg models download sam3
"""
from __future__ import annotations

import os
import threading
from typing import Optional

# Fall back to CPU for ops unimplemented on MPS instead of failing outright (must be set before torch is first used)
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

SAM3_MODEL_ID = "facebook/sam3"
SAM3_LOCAL_DIR = "checkpoints/sam3"  # where `omnisg models download sam3` puts the weights


def _model_source(checkpoint_dir: Optional[str] = None) -> str:
    """Prefer local checkpoints/sam3 (or the config-specified dir); otherwise fall back to the HF id (uses the cache)."""
    from pathlib import Path

    local = Path(checkpoint_dir or SAM3_LOCAL_DIR)
    if (local / "config.json").exists():
        return str(local)
    return SAM3_MODEL_ID

_LOCK = threading.Lock()
_STATE: dict = {}


def _load_hf_token() -> None:
    """facebook/sam3 is a gated repo: read HF_TOKEN from .env (if present)."""
    from ..llm.client import _load_dotenv

    _load_dotenv()


def _require_deps():
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "sam3_cascade needs local inference deps: run "
            "pip install 'omnisg[image]' (torch + transformers), "
            "then omnisg models download sam3 to fetch the weights."
        ) from exc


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
    """Load and cache the Sam3 model/processor (in-process singleton; first call is slow)."""
    with _LOCK:
        if _STATE.get("device") == device and "model" in _STATE:
            return _STATE["model"], _STATE["processor"]
        from huggingface_hub.errors import GatedRepoError
        from transformers import Sam3Model, Sam3Processor

        _load_hf_token()
        source = _model_source(checkpoint_dir)
        try:
            model = Sam3Model.from_pretrained(source).to(device).eval()
            processor = Sam3Processor.from_pretrained(source)
        except GatedRepoError as exc:
            raise RuntimeError(
                "facebook/sam3 is a gated repo: (1) log in to huggingface.co and accept "
                "the license at https://huggingface.co/facebook/sam3; "
                "(2) create a token at https://huggingface.co/settings/tokens "
                "and put HF_TOKEN=hf_... in the project .env; (3) rerun."
            ) from exc
        _STATE.update({"model": model, "processor": processor, "device": device})
        return model, processor


def segment_concept(image_path: str, concept: str, *,
                    score_threshold: float = 0.5,
                    device: str = "auto",
                    checkpoint_dir: Optional[str] = None) -> list[dict]:
    """SAM3 Promptable Concept Segmentation: text prompt → all instances of the concept.

    Returns [{"mask": HxW bool ndarray, "box": [x0,y0,x1,y1] pixels, "score": float}],
    sorted by score descending.
    """
    _require_deps()
    import numpy as np
    import torch
    from PIL import Image

    dev = pick_device(device)
    model, processor = _load(dev, checkpoint_dir)
    image = Image.open(image_path).convert("RGB")

    inputs = processor(images=image, text=concept, return_tensors="pt").to(dev)
    with torch.no_grad():
        outputs = model(**inputs)
    results = processor.post_process_instance_segmentation(
        outputs,
        threshold=score_threshold,
        mask_threshold=0.5,
        target_sizes=[(image.height, image.width)],
    )[0]

    instances: list[dict] = []
    masks = results.get("masks")
    boxes = results.get("boxes")
    scores = results.get("scores")
    if masks is None or len(masks) == 0:
        return instances
    for i in range(len(masks)):
        mask = masks[i].detach().to("cpu").numpy().astype(bool)
        if not mask.any():
            continue
        if boxes is not None:
            box = [float(v) for v in boxes[i].detach().to("cpu").tolist()]
        else:  # derive bbox from the mask
            ys, xs = np.where(mask)
            box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
        score = float(scores[i]) if scores is not None else 1.0
        instances.append({"mask": mask, "box": box, "score": score})
    instances.sort(key=lambda r: r["score"], reverse=True)
    return instances
