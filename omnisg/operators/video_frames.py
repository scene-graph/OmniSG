"""Video modality, step 1: keyframe sampling (OmniSG-Design.md §4.3).

Default adaptive sampling (video.sampling: adaptive): first scan downsampled
grayscale frames at a candidate stride, accumulating inter-frame change, then
take max_frames keyframes at equal quantiles of the "cumulative change curve"
-- segments dense in visual change get more keyframes, static segments
automatically degrade to uniform sampling. video.sampling: uniform is purely
uniform. Keyframes are written as jpg for per-frame VLM parsing and grounding
reuse.
"""
from __future__ import annotations

import math
from pathlib import Path

from ..core.context import PipelineContext
from ..core.registry import register


def _candidate_grid(total: int, fps: float, candidate_fps: float | None) -> list[int]:
    """Candidate frame indices. ``candidate_fps`` set: one candidate every 1/candidate_fps
    seconds (index round(k*fps/candidate_fps), no drift; every frame when the video is not
    faster than candidate_fps). Unset: legacy grid of <=200 candidates."""
    if not candidate_fps:
        stride = max(1, total // 200)
        return list(range(0, total, stride))
    step = max(1.0, fps / float(candidate_fps))
    grid, k = [], 0
    while True:
        i = int(round(k * step))
        if i >= total:
            break
        if not grid or i != grid[-1]:
            grid.append(i)
        k += 1
    return grid or [0]


def _adaptive_indices(path: str, total: int, n: int, fps: float = 25.0,
                      candidate_fps: float | None = None) -> list[int]:
    """Cumulative-change equal-quantile sampling. Returns up to n ascending frame
    indices (first frame included)."""
    import cv2
    import numpy as np

    grid = _candidate_grid(total, fps, candidate_fps)
    wanted = set(grid)
    cap = cv2.VideoCapture(path)
    cand_idx: list[int] = []
    diffs: list[float] = []
    prev = None
    idx = 0
    last = grid[-1]
    while idx <= last:
        if not cap.grab():
            break
        if idx in wanted:
            ok, frame = cap.retrieve()
            if not ok:
                break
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
    # importance = change magnitude + 0.5x mean baseline (static video -> equidistant)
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


def _frame_descriptor(frame, cfg: dict):
    """ORB keypoints/descriptors on a downscaled grey frame + an HSV colour histogram
    (fallback for texture-poor frames such as a bare wall)."""
    import cv2

    width = int(cfg.get("resize_width", 320))
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (width, max(1, round(h * width / w))))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=int(cfg.get("orb_features", 400)))
    kps, desc = orb.detectAndCompute(gray, None)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return {"n": 0 if desc is None else len(desc), "desc": desc, "hist": hist}


def frame_similarity(a: dict, b: dict, cfg: dict) -> float:
    """Shared-content similarity in [0, 1]: share of ORB keypoints with a ratio-test match
    (robust to camera translation/rotation); HSV histogram correlation when either frame
    has fewer than ``min_keypoints`` keypoints."""
    import cv2

    min_kp = int(cfg.get("min_keypoints", 25))
    if a["n"] < min_kp or b["n"] < min_kp:
        return max(0.0, float(cv2.compareHist(a["hist"], b["hist"], cv2.HISTCMP_CORREL)))
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    ratio = float(cfg.get("ratio", 0.75))
    good = 0
    for pair in matcher.knnMatch(a["desc"], b["desc"], k=2):
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            good += 1
    return good / max(1, min(a["n"], b["n"]))


_EMBEDDER: dict = {}


def _siglip_embeddings(frames: list, cfg: dict):
    """L2-normalised SigLIP2 image embeddings (rows) for BGR frames."""
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    model_path = str(cfg.get("embedding_model", "google/siglip2-large-patch16-256"))
    device = str(cfg.get("device", "auto"))
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    key = (model_path, device)
    if key not in _EMBEDDER:
        processor = AutoProcessor.from_pretrained(model_path)
        model = AutoModel.from_pretrained(model_path).to(device).eval()
        _EMBEDDER[key] = (processor, model)
    processor, model = _EMBEDDER[key]
    out = []
    batch = int(cfg.get("batch_size", 16))
    for i in range(0, len(frames), batch):
        images = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames[i:i + batch]]
        pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
        with torch.no_grad():
            feats = model.get_image_features(pixel_values=pixels)
        feats = getattr(feats, "pooler_output", feats)
        out.append(torch.nn.functional.normalize(feats.float(), dim=-1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 1), np.float32)


def novelty_augment(path: str, base: list[int], candidates: list[int], max_total: int,
                    cfg: dict) -> dict:
    """Add keyframes until every candidate frame has a keyframe sharing enough content with it.

    Greedy: while some candidate's best similarity to the current keyframes is below
    ``min_similarity`` (and the cap allows), add the least-covered candidate as a keyframe.
    ``method``: ``siglip2`` (default; cosine of SigLIP2 image embeddings, viewpoint-robust
    semantic content) or ``orb`` (shared ORB keypoints, model-free).
    Returns {"indices", "added": [{"frame", "best_similarity_before"}], "uncovered", ...}.
    """
    import cv2

    tau = float(cfg.get("min_similarity", 0.85))
    if not 0 < tau <= 1:
        raise ValueError("video.novelty.min_similarity must be in (0, 1]")
    method = str(cfg.get("method", "siglip2"))
    if method not in ("siglip2", "orb"):
        raise ValueError("video.novelty.method must be siglip2 or orb")
    wanted = sorted(set(candidates) | set(base))
    cap = cv2.VideoCapture(path)
    frames, idx, want = {}, 0, set(wanted)
    while idx <= wanted[-1]:
        if not cap.grab():
            break
        if idx in want:
            ok, frame = cap.retrieve()
            if ok:
                frames[idx] = frame
        idx += 1
    cap.release()
    order = sorted(frames)
    if method == "siglip2":
        emb = _siglip_embeddings([frames[i] for i in order], cfg)
        row = {f: r for r, f in enumerate(order)}

        def sim(a, b):
            return float(emb[row[a]] @ emb[row[b]])
    else:
        desc = {i: _frame_descriptor(frames[i], cfg) for i in order}

        def sim(a, b):
            return frame_similarity(desc[a], desc[b], cfg)
    keys = [k for k in base if k in frames]
    pool = [c for c in candidates if c in frames]
    best = {c: max((sim(c, k) for k in keys), default=0.0) for c in pool}
    for k in keys:
        best[k] = 1.0
    added = []
    while len(keys) < max_total:
        c = min(pool, key=lambda x: (best[x], x), default=None)
        if c is None or best[c] >= tau:
            break
        added.append({"frame": int(c), "best_similarity_before": round(float(best[c]), 4)})
        keys.append(c)
        best[c] = 1.0
        for x in pool:
            if best[x] < tau:
                best[x] = max(best[x], sim(x, c))
    uncovered = sorted(int(x) for x in pool if best[x] < tau)
    return {"indices": sorted(set(keys)), "added": added, "uncovered": uncovered,
            "min_similarity": tau, "method": method,
            "candidate_best_similarity": {int(x): round(float(best[x]), 4) for x in pool}}


def keyframe_budget(video_cfg: dict, duration: float, total_frames: int) -> int:
    """Number of keyframes. Without ``seconds_per_keyframe`` this is the legacy fixed
    ``max_frames``; with it, ceil(duration / seconds_per_keyframe) clamped to
    [min_frames, max_frames] (max_frames is then a cap)."""
    max_frames = int(video_cfg.get("max_frames", 8))
    spk = video_cfg.get("seconds_per_keyframe")
    if spk:
        spk = float(spk)
        if spk <= 0:
            raise ValueError("video.seconds_per_keyframe must be > 0")
        min_frames = int(video_cfg.get("min_frames", 1))
        if min_frames > max_frames:
            raise ValueError("video.min_frames must be <= video.max_frames")
        wanted = max(min_frames, min(max_frames, math.ceil(duration / spk - 1e-9)))
    else:
        wanted = max_frames
    return max(1, min(wanted, total_frames))


def probe_video(path: str) -> dict:
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"cannot open video file: {path}")
    raw_fps = cap.get(cv2.CAP_PROP_FPS)
    fps = raw_fps or 25.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {"fps": fps, "fps_estimated": not raw_fps, "frames": frames, "width": width, "height": height,
            "duration": frames / fps if fps else 0.0}


@register("video_keyframes")
def video_keyframes(ctx: PipelineContext) -> PipelineContext:
    import cv2

    if not ctx.source_file:
        raise ValueError("video modality requires ctx.source_file")
    info = probe_video(ctx.source_file)
    video_cfg = ctx.config.get("video") or {}
    n = keyframe_budget(video_cfg, info["duration"], info["frames"])
    candidate_fps = video_cfg.get("candidate_fps")
    sampling = str(video_cfg.get("sampling", "adaptive"))
    if sampling == "adaptive" and n > 1:
        indices = _adaptive_indices(ctx.source_file, info["frames"], n, info["fps"],
                                    float(candidate_fps) if candidate_fps else None)
    else:  # uniform: n equidistant frames (near first and last included)
        indices = [round(i * (info["frames"] - 1) / max(1, n - 1)) for i in range(n)]
    novelty_cfg = video_cfg.get("novelty") or {}
    novelty = None
    if novelty_cfg.get("enabled"):
        # Content coverage: every candidate frame must share enough content with a keyframe;
        # otherwise new scene content (never seen by the VLM) would never be tracked.
        grid = _candidate_grid(info["frames"], info["fps"],
                               float(candidate_fps) if candidate_fps else None)
        max_total = int(novelty_cfg.get("max_total", video_cfg.get("max_frames", 8)))
        novelty = novelty_augment(ctx.source_file, list(indices), grid, max_total, novelty_cfg)
        indices = novelty["indices"]

    out_dir = Path(video_cfg.get("artifact_dir") or
                   Path(ctx.source_file).parent / (Path(ctx.source_file).stem + "_omnisg")) / "keyframes"
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(ctx.source_file)
    keyframes = []
    for i, frame_idx in enumerate(dict.fromkeys(indices)):  # dedup, order-preserving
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
    ctx.state["keyframe_budget"] = {"requested": n, "actual": len(keyframes),
                                    "novelty_added": len(novelty["added"]) if novelty else 0}
    if novelty is not None:
        ctx.state["keyframe_novelty"] = novelty
        if novelty["uncovered"]:
            ctx.state.setdefault("warnings", []).append(
                f"novelty cap reached: {len(novelty['uncovered'])} candidate frames still below "
                f"min_similarity {novelty['min_similarity']}")
    if len(keyframes) != n + (len(novelty["added"]) if novelty else 0):
        ctx.state.setdefault("warnings", []).append(
            f"keyframe sampling returned {len(keyframes)} frames, requested {n}")
    if info.get("fps_estimated"):
        ctx.state.setdefault("warnings", []).append("video fps unavailable; assumed 25")
    mode_note = "adaptive (change-quantile)" if sampling == "adaptive" and n > 1 else "uniform"
    ctx.state["_last_summary"] = (
        f"duration {info['duration']:.1f}s / {info['frames']} frames → "
        f"{mode_note} sampling, {len(keyframes)}/{n} keyframes"
        + (f" (+{len(novelty['added'])} novelty keyframes)" if novelty else ""))
    ctx.state["_last_output"] = {"video_info": {k: v for k, v in info.items()},
                                 "keyframes": [{k: v for k, v in kf.items() if k != "path"}
                                               for kf in keyframes],
                                 **({"novelty": novelty} if novelty else {})}
    return ctx
