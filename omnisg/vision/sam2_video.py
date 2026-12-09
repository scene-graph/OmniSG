"""SAM 2.1 video propagation backend (transformers Sam2VideoModel, streaming memory bank).

The dense track engine for M4 phase B: `VideoTracker` maintains one inference
session covering the whole clip (frames sampled by stride), supporting
  1. registering a new object with a point prompt at any frame (join mid-video
     when a new object enters);
  2. segment-wise propagation (keyframe → next keyframe): propagation outputs are
     IoU-matched against detections before continuing, giving "detect ↔ propagate"
     alternating identity association.

Weights are shared with sam2_backend (checkpoints/sam2; Sam2VideoModel loads the
memory modules from the same snapshot). Works on Mac MPS / CUDA / CPU.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Optional

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from .sam2_backend import SAM2_LOCAL_DIR, SAM2_MODEL_ID, pick_device

_LOCK = threading.Lock()
_STATE: dict = {}  # model/processor reused across VideoTracker instances (a new session per video)

# Total pixel budget for raw frames resident in the session (uint8 RGB): when
# exceeded, stride is enlarged automatically so long / 4K videos don't exhaust memory.
_PIXEL_BUDGET = 1.2e9


def available(checkpoint_dir: Optional[str] = None) -> bool:
    """Dense propagation is enabled only when weights are ready and torch/transformers import."""
    try:
        import torch  # noqa: F401
        from transformers import Sam2VideoModel  # noqa: F401
    except ImportError:
        return False
    local = Path(checkpoint_dir or SAM2_LOCAL_DIR)
    return (local / "config.json").exists()


def _model_source(checkpoint_dir: Optional[str] = None) -> str:
    local = Path(checkpoint_dir or SAM2_LOCAL_DIR)
    if (local / "config.json").exists():
        return str(local)
    return SAM2_MODEL_ID


def _torch_dtype(name):
    import torch

    table = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
    if name not in table:
        raise ValueError(f"sam2.dtype must be one of {sorted(table)}, got {name!r}")
    return table[name]


def _load(device: str, checkpoint_dir: Optional[str] = None, dtype: str = "float32"):
    with _LOCK:
        if _STATE.get("device") == device and _STATE.get("dtype") == dtype and "model" in _STATE:
            return _STATE["model"], _STATE["processor"]
        from transformers import Sam2VideoModel, Sam2VideoProcessor

        source = _model_source(checkpoint_dir)
        model = Sam2VideoModel.from_pretrained(source).to(device=device, dtype=_torch_dtype(dtype)).eval()
        processor = Sam2VideoProcessor.from_pretrained(source)
        _STATE.update({"model": model, "processor": processor, "device": device, "dtype": dtype})
        return model, processor


class VideoTracker:
    """One instance per video; frames (sampled by stride) stay in memory, objects are registered incrementally, propagation runs segment-wise."""

    def __init__(self, video_path: str, *, stride: int = 1,
                 device: str = "auto", checkpoint_dir: Optional[str] = None,
                 state_device: Optional[str] = None, dtype: str = "float32",
                 pixel_budget: Optional[float] = None):
        """``state_device="cpu"`` keeps the per-object memory bank off the GPU (same results, slower);
        ``dtype`` = float32 (default) | bfloat16 | float16 (model and session both cast).
        ``pixel_budget`` = max raw-frame bytes held in host memory before stride is enlarged
        (default ``_PIXEL_BUDGET``); raise it to keep stride 1 on long high-resolution videos."""
        import cv2
        import torch
        from PIL import Image

        self.device = pick_device(device)
        self.model, self.processor = _load(self.device, checkpoint_dir, dtype)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"cannot open video file: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        # Pixel budget: enlarge stride automatically when needed (equivalent to tracking a downsampled version of very long / high-res videos)
        budget = float(_PIXEL_BUDGET if pixel_budget is None else pixel_budget)
        if not budget > 0:
            raise ValueError("pixel_budget must be positive")
        need = total / max(1, stride) * w * h * 3
        while need > budget:
            stride += 1
            need = total / stride * w * h * 3
        self.stride = max(1, int(stride))

        frames, meta = [], []
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % self.stride == 0:
                frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                meta.append({"frame": idx, "time": round(idx / fps, 3)})
            idx += 1
        cap.release()
        if not frames:
            raise ValueError(f"failed to extract frames from video: {video_path}")
        self.frames_meta = meta          # dense_idx → {frame(abs), time}
        self.num_frames = len(frames)
        self.session = self.processor.init_video_session(
            video=frames, inference_device=self.device,
            inference_state_device=state_device,
            video_storage_device="cpu", dtype=_torch_dtype(dtype))
        self._h = int(self.session.video_height)
        self._w = int(self.session.video_width)

    # ---------------------------------------------------------------- helpers
    def dense_index_of(self, abs_frame: int) -> int:
        """Absolute frame number → nearest dense index."""
        i = round(abs_frame / self.stride)
        return max(0, min(i, self.num_frames - 1))

    def _postprocess(self, pred_masks):
        masks = self.processor.post_process_masks(
            [pred_masks], original_sizes=[[self._h, self._w]], binarize=True)[0]
        return masks  # [num_objs, 1, H, W] bool tensor

    @property
    def obj_ids(self) -> list[int]:
        return list(self.session.obj_ids)

    # ---------------------------------------------------------------- actions
    def add_object(self, obj_id: int, dense_idx: int,
                   point: Optional[tuple[float, float]] = None,
                   box: Optional[list[float]] = None,
                   mask: Optional["object"] = None) -> Optional["object"]:
        """Register (or re-anchor) an object at frame dense_idx; return that frame's mask (HxW bool).

        Prompts, one of or combined: mask (a whole-object mask straight from SAM3
        concept segmentation, no granularity ambiguity — best) > point+box combined
        (the box constrains extent, the point resolves part/whole ambiguity) > single point.
        box is [x, y, w, h] in pixels.
        """
        import numpy as np
        import torch

        kwargs: dict = {}
        if mask is not None:
            kwargs["input_masks"] = np.asarray(mask, dtype=bool)
        else:
            if point is not None:
                kwargs["input_points"] = [[[list(point)]]]
                kwargs["input_labels"] = [[[1]]]
            if box is not None:
                x, y, w, h = box
                kwargs["input_boxes"] = [[[x, y, x + w, y + h]]]
        if not kwargs:
            return None
        self.processor.add_inputs_to_inference_session(
            self.session, frame_idx=dense_idx, obj_ids=obj_id, **kwargs)
        with torch.no_grad():
            out = self.model(inference_session=self.session, frame_idx=dense_idx)
        masks = self._postprocess(out.pred_masks)
        # forward returns masks for all registered objects, ordered by session.obj_ids;
        # this function is also used to re-anchor existing objects (drift correction), so locate the row by id
        row = self.obj_ids.index(obj_id)
        out_mask = masks[row, 0].cpu().numpy().astype(bool)
        return out_mask if out_mask.any() else None

    def propagate(self, start_dense_idx: int, count: Optional[int] = None):
        """Propagate forward from start for count frames (None = to the end), streaming results.

        Yields (dense_idx, {obj_id: HxW bool mask | None}) per frame, including the
        start frame itself; the generator form lets the caller RLE-compress while
        propagating, so long segments don't pile up in memory.
        """
        import torch

        with torch.no_grad():
            for out in self.model.propagate_in_video_iterator(
                    self.session, start_frame_idx=start_dense_idx,
                    max_frame_num_to_track=count):
                masks = self._postprocess(out.pred_masks).cpu().numpy()
                per_obj = {}
                for j, obj_id in enumerate(self.obj_ids):
                    m = masks[j, 0].astype(bool)
                    per_obj[obj_id] = m if m.any() else None
                yield out.frame_idx, per_obj
