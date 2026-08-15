"""Pointcloud pipeline, step 4: 实例命名（多视角 crop → VLM 投票）。

每个实例选**可见性最好**（投影像素最多）的 K 个渲染视角，裁剪该实例区域
（含 20% 上下文 padding）分别送 VLM 命名，多数投票定 label——单视角的
遮挡/歧义被投票抑制。双粒度命名与图像/文本模态一致：
  label     —— 从 3DSSG 160 类词表中选（闭集对齐，评测可直接对标）
  raw_label —— 自由的自然语言细粒度描述（"wooden office desk"）
GT 上限模式下分割来自标注，但命名仍走 VLM（只解耦分割误差）。
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..core.context import PipelineContext
from ..core.registry import register
from ..llm import LLMClient, resolve_model

LABEL_SYSTEM = """\
You are a 3D object recognizer. You see a cropped region of a rendered indoor
scene. The TARGET instance is shown at FULL brightness; everything else is
DARKENED and is only context. Name the bright target — NOT the most salient
object in the crop. For example, if a bright wall surrounds a darkened bed,
the answer is "wall", not "bed".

Return ONLY a JSON object:
{"label": "one class from the vocabulary below",
 "raw_label": "free-form fine-grained name, e.g. 'wooden office desk'",
 "attributes": ["visible properties like color/material/state"]}

Vocabulary (choose label EXACTLY from this list):
{vocab}"""

LABEL_USER = """Name the BRIGHT (highlighted) 3D object instance. Respond with JSON only.

Instance size: {size_m} m (W x D x H)
Dominant color: {color}
Height of instance bottom above scene floor: {height_m} m"""

_BASIC_COLORS = {
    "red": (200, 60, 60), "green": (70, 160, 90), "blue": (70, 100, 190),
    "yellow": (210, 200, 80), "orange": (220, 140, 60), "purple": (140, 90, 170),
    "brown": (130, 92, 60), "white": (235, 235, 235), "gray": (128, 128, 128),
    "black": (35, 35, 35),
}


def dominant_color_name(colors) -> str:
    import numpy as np

    if colors is None or not len(colors):
        return "unknown"
    mean = np.asarray(colors, dtype=np.float32).mean(axis=0)
    names = list(_BASIC_COLORS)
    dists = [np.linalg.norm(mean - np.array(v, dtype=np.float32))
             for v in _BASIC_COLORS.values()]
    return names[int(np.argmin(dists))]


def load_vocab() -> list[str]:
    path = Path(__file__).resolve().parent.parent / "resources" / "dssg_classes.txt"
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


@register("pc_label")
def pc_label(ctx: PipelineContext) -> PipelineContext:
    import numpy as np
    from PIL import Image

    data = ctx.state.get("pc")
    instances = ctx.state.get("instances")
    views = ctx.state.get("views")
    if data is None or instances is None or not views:
        raise ValueError("pc_label requires pc + instances + views")
    cfg = ctx.config.get("pointcloud") or {}
    # 上限研究模式：label_source=hint 直接采用分割阶段的提示（GT 模式 =
    # semseg 标注名、sam3 模式 = 概念名），跳过 VLM——把命名误差从
    # 分割/关系误差中剥离出来单独归因
    if str(cfg.get("label_source", "vlm")) == "hint":
        instances = ctx.state["instances"]
        for inst in instances:
            inst.update({"label": inst.get("hint") or "object",
                         "raw_label": None, "attributes": [], "votes": 0})
        ctx.state["_last_summary"] = (
            f"instance naming: {len(instances)} instances from segmentation hints "
            f"(label_source=hint, VLM skipped — upper-bound study mode)")
        ctx.state["_last_output"] = {
            "instances": [{"id": i["id"], "label": i["label"]} for i in instances]}
        return ctx
    votes = int(cfg.get("label_votes", 3))
    pc_dir = Path(ctx.state["pc_dir"])
    instance_of_point = ctx.state["instance_of_point"]
    z_floor = float(np.percentile(data["points"][:, 2], 1))

    entry = resolve_model(ctx.model, ctx.config.get("registry"))
    ctx.model = entry["name"]
    client = LLMClient(entry)
    vocab = load_vocab()
    vocab_line = ", ".join(vocab)

    # 每视角一次性算出各实例的像素分布（选最佳视角 + 裁剪都用它）
    view_pix: list[np.ndarray] = []  # (H,W) 每像素实例 id（-1 空）
    for v in views:
        im = v["index_map"]
        pix = np.where(im >= 0, instance_of_point[np.clip(im, 0, None)], -1)
        view_pix.append(pix)

    def crop_for(inst_id: int, vi: int) -> str | None:
        target = view_pix[vi] == inst_id
        ys, xs = np.nonzero(target)
        if len(xs) < 50:
            return None
        h, w = view_pix[vi].shape
        pad_x = max(20, int((xs.max() - xs.min()) * 0.2))
        pad_y = max(20, int((ys.max() - ys.min()) * 0.2))
        box = (max(0, xs.min() - pad_x), max(0, ys.min() - pad_y),
               min(w, xs.max() + pad_x), min(h, ys.max() + pad_y))
        out = pc_dir / f"crop_i{inst_id}_v{vi}.jpg"
        with Image.open(views[vi]["path"]) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32)
            # 目标标记：非目标像素压暗（墙/地板这类大实例的 crop 覆盖全景，
            # 不标记目标时 VLM 会去命名画面里最显眼的家具而非目标本身）
            arr[~target] *= 0.35
            Image.fromarray(arr.astype(np.uint8)).crop(box).save(out, quality=90)
        return str(out)

    def name_instance(inst: dict) -> dict:
        i = inst["id"]
        pts = data["points"][inst["point_idx"]]
        cols = (data["colors"][inst["point_idx"]]
                if data["colors"] is not None else None)
        counts = [int((vp == i).sum()) for vp in view_pix]
        best_views = sorted(range(len(views)), key=lambda vi: -counts[vi])[:votes]
        size = pts.max(axis=0) - pts.min(axis=0)
        user = LABEL_USER.format(
            size_m=" x ".join(f"{s:.2f}" for s in size),
            color=dominant_color_name(cols),
            height_m=f"{float(pts[:, 2].min()) - z_floor:.2f}")
        ballots = []
        for vi in best_views:
            if counts[vi] < 50:
                continue
            crop = crop_for(i, vi)
            if not crop:
                continue
            try:
                raw = client.chat_json(
                    LABEL_SYSTEM.replace("{vocab}", vocab_line), user, images=[crop])
            except Exception:
                continue
            label = (raw.get("label") or "").strip().lower()
            if label:
                ballots.append({"label": label,
                                "raw_label": (raw.get("raw_label") or "").strip(),
                                "attributes": [a for a in raw.get("attributes", []) if a]})
        if not ballots:  # VLM 全部失败：退回分割阶段的概念/GT 提示
            return {"label": inst.get("hint") or "object", "raw_label": None,
                    "attributes": [], "votes": 0}
        from collections import Counter

        tally = Counter(b["label"] for b in ballots)
        label, _ = tally.most_common(1)[0]
        best = next(b for b in ballots if b["label"] == label)
        return {"label": label, "raw_label": best["raw_label"] or None,
                "attributes": best["attributes"], "votes": len(ballots)}

    with ThreadPoolExecutor(max_workers=4) as pool:
        named = list(pool.map(name_instance, instances))
    for inst, res in zip(instances, named):
        inst.update(res)

    total_votes = sum(r["votes"] for r in named)
    ctx.state["_last_summary"] = (
        f"instance naming: {len(instances)} instances (up to {votes} view votes each, "
        f"{total_votes} calls total; label=3DSSG vocabulary / raw=natural language)")
    ctx.state["_last_output"] = {
        "instances": [{"id": inst["id"], "label": inst["label"],
                       "raw_label": inst.get("raw_label"),
                       "votes": inst["votes"]} for inst in instances]}
    return ctx
