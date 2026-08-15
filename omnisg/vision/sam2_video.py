"""SAM 2.1 视频传播后端（transformers Sam2VideoModel，流式 memory bank）。

M4 阶段B 的稠密 track 引擎：`VideoTracker` 维护一个覆盖全片（按 stride 抽帧）
的推理 session，支持
  ① 在任意帧用点提示注册新对象（新物体入场时中途加入）；
  ② 分段传播（keyframe → 下一 keyframe），propagation 输出与检测做 IoU 匹配
     后再继续，实现"检测 ↔ 传播"交替的身份关联。

权重与 sam2_backend 共用（checkpoints/sam2，Sam2VideoModel 从同一 snapshot
加载 memory 模块）。Mac MPS / CUDA / CPU 均可。
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Optional

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from .sam2_backend import SAM2_LOCAL_DIR, SAM2_MODEL_ID, pick_device

_LOCK = threading.Lock()
_STATE: dict = {}  # 模型/processor 跨 VideoTracker 实例复用（session 每视频新建）

# session 里常驻的原始帧总像素预算（uint8 RGB）：超出则自动加大 stride，
# 防止长视频 / 4K 视频把内存吃满。
_PIXEL_BUDGET = 1.2e9


def available(checkpoint_dir: Optional[str] = None) -> bool:
    """权重就绪且 torch/transformers 可导入才启用稠密传播。"""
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


def _load(device: str, checkpoint_dir: Optional[str] = None):
    with _LOCK:
        if _STATE.get("device") == device and "model" in _STATE:
            return _STATE["model"], _STATE["processor"]
        from transformers import Sam2VideoModel, Sam2VideoProcessor

        source = _model_source(checkpoint_dir)
        model = Sam2VideoModel.from_pretrained(source).to(device).eval()
        processor = Sam2VideoProcessor.from_pretrained(source)
        _STATE.update({"model": model, "processor": processor, "device": device})
        return model, processor


class VideoTracker:
    """一个视频一个实例；frames 按 stride 常驻内存，对象逐步注册、分段传播。"""

    def __init__(self, video_path: str, *, stride: int = 1,
                 device: str = "auto", checkpoint_dir: Optional[str] = None):
        import cv2
        import torch
        from PIL import Image

        self.device = pick_device(device)
        self.model, self.processor = _load(self.device, checkpoint_dir)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"cannot open video file: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        # 像素预算：必要时自动放大 stride（等价于对超长/超清视频降采样跟踪）
        need = total / max(1, stride) * w * h * 3
        while need > _PIXEL_BUDGET:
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
            video_storage_device="cpu", dtype=torch.float32)
        self._h = int(self.session.video_height)
        self._w = int(self.session.video_width)

    # ---------------------------------------------------------------- helpers
    def dense_index_of(self, abs_frame: int) -> int:
        """绝对帧号 → 最近的 dense 索引。"""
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
        """在 dense_idx 帧注册（或重新锚定）对象，返回该帧的 mask（HxW bool）。

        提示三选一或组合：mask（SAM3 概念分割直出的整物 mask，无粒度歧义，
        最优）> 点+框联合（框约束 extent、点消除部件/整体歧义）> 单点。
        box 为 [x, y, w, h] 像素。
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
        # forward 返回全部已注册对象的 mask，按 session.obj_ids 排序；
        # 该函数也用于对已有对象重新锚定（drift 校正），故按 id 定位行
        row = self.obj_ids.index(obj_id)
        out_mask = masks[row, 0].cpu().numpy().astype(bool)
        return out_mask if out_mask.any() else None

    def propagate(self, start_dense_idx: int, count: Optional[int] = None):
        """从 start 向后传播 count 帧（None = 到片尾），流式生成结果。

        逐帧 yield (dense_idx, {obj_id: HxW bool mask | None})，包含 start 帧
        本身；生成器形态让调用方边传播边 RLE 压缩，长片段不憋内存。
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
