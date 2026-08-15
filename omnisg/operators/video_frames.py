"""Video modality, step 1: 关键帧采样（OmniSG-Design.md §4.3）。

默认自适应采样（video.sampling: adaptive）：先按候选步长扫一遍降采样灰度
帧、累计相邻帧变化量，再在"累计变化曲线"的等分位处取 max_frames 个关键
帧——画面变化集中的片段分到更多关键帧，静止片段自动退化为均匀采样。
video.sampling: uniform 则为纯均匀。关键帧落盘为 jpg 供逐帧 VLM 解析与
grounding 复用。
"""
from __future__ import annotations

from pathlib import Path

from ..core.context import PipelineContext
from ..core.registry import register


def _adaptive_indices(path: str, total: int, n: int) -> list[int]:
    """累计变化等分位采样。返回 n 个升序帧号（含首帧）。"""
    import cv2
    import numpy as np

    cand_stride = max(1, total // 200)  # ≤200 个候选帧
    cap = cv2.VideoCapture(path)
    cand_idx: list[int] = []
    diffs: list[float] = []
    prev = None
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % cand_stride == 0:
            small = cv2.cvtColor(cv2.resize(frame, (64, 64)), cv2.COLOR_BGR2GRAY)
            small = small.astype(np.float32)
            if prev is not None:
                diffs.append(float(np.abs(small - prev).mean()))
            cand_idx.append(idx)
            prev = small
        idx += 1
    cap.release()
    if len(cand_idx) <= n:
        return cand_idx or [0]
    # importance = 变化量 + 0.5×均值基线（静止视频 → 等距）
    diffs = np.array(diffs, dtype=np.float64)
    baseline = 0.5 * (diffs.mean() if diffs.mean() > 0 else 1.0)
    importance = diffs + baseline
    cum = np.concatenate([[0.0], np.cumsum(importance)])
    targets = [cum[-1] * k / (n - 1) for k in range(n)]
    picked = []
    for t in targets:
        j = int(np.searchsorted(cum, t))
        picked.append(cand_idx[min(j, len(cand_idx) - 1)])
    return sorted(dict.fromkeys(picked))


def probe_video(path: str) -> dict:
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"cannot open video file: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {"fps": fps, "frames": frames, "width": width, "height": height,
            "duration": frames / fps if fps else 0.0}


@register("video_keyframes")
def video_keyframes(ctx: PipelineContext) -> PipelineContext:
    import cv2

    if not ctx.source_file:
        raise ValueError("video modality requires ctx.source_file")
    info = probe_video(ctx.source_file)
    video_cfg = ctx.config.get("video") or {}
    max_frames = int(video_cfg.get("max_frames", 8))
    n = max(1, min(max_frames, info["frames"]))
    sampling = str(video_cfg.get("sampling", "adaptive"))
    if sampling == "adaptive" and n > 1:
        indices = _adaptive_indices(ctx.source_file, info["frames"], n)
    else:  # uniform：等距取 n 帧（含首尾附近）
        indices = [round(i * (info["frames"] - 1) / max(1, n - 1)) for i in range(n)]

    out_dir = Path(ctx.source_file).parent / "keyframes"
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(ctx.source_file)
    keyframes = []
    for i, frame_idx in enumerate(dict.fromkeys(indices)):  # 去重保序
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            continue
        path = out_dir / f"kf_{i:02d}.jpg"
        cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
        keyframes.append({"index": i, "frame": int(frame_idx),
                          "time": round(frame_idx / info["fps"], 2),
                          "path": str(path)})
    cap.release()
    if not keyframes:
        raise ValueError("video keyframe extraction failed (0 frames)")

    ctx.state["video_info"] = info
    ctx.state["keyframes"] = keyframes
    mode_note = "adaptive (change-quantile)" if sampling == "adaptive" and n > 1 else "uniform"
    ctx.state["_last_summary"] = (
        f"duration {info['duration']:.1f}s / {info['frames']} frames → "
        f"{mode_note} sampling, {len(keyframes)} keyframes")
    ctx.state["_last_output"] = {"video_info": {k: v for k, v in info.items()},
                                 "keyframes": [{k: v for k, v in kf.items() if k != "path"}
                                               for kf in keyframes]}
    return ctx
