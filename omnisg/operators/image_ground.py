"""Image modality, step 3: node grounding.

M2 阶段 A 默认算子 `vlm_box_ground`：再调一次 VLM 让它给每个实体框出
bounding box（0-1000 归一化坐标 → 像素）。无需本地模型即可用。

阶段 B 的 `sam3_cascade`（SAM3 直出 + GroundingDINO 回退出精细 mask，
OmniSG-Design.md §4.2）在此注册占位：装好 [image] 依赖后替换实现即可，
pipeline YAML 里把 ground 步骤的 op 换成 sam3_cascade 无需改其他代码。
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from ..core.context import PipelineContext
from ..core.registry import register
from ..core.schema import Edge, ImageGrounding, Meta, Node, SceneGraph
from ..llm import LLMClient, resolve_model

SYSTEM_PROMPT = """\
You are an object localization assistant. Locate EXACTLY ONE entity in the
image with one tight bounding box AND one representative point.

Return ONLY a JSON object:
{"found": true, "bbox_1000": [x0, y0, x1, y1], "point_1000": [x, y]}
or, if the entity is not visible:
{"found": false}

Coordinates are integers on a 0-1000 scale relative to image width/height
(x0,y0 = top-left, x1,y1 = bottom-right). The box must cover the full visible
extent of this entity and nothing else.

point_1000 is CRITICAL: it must lie ON a visible pixel of this entity itself —
NEVER on another object that overlaps or occludes it. For background regions
like lake/sky/road, pick a point on a clearly visible, unoccluded part (NOT the
box center if something else sits there)."""

USER_TEMPLATE = """Locate this entity with one bounding box. Respond with JSON only.

Entity: {name}
Class: {label}{attrs}
If several similar objects are present, pick the one best matching the description above."""

# —— batch 模式（config: grounding_batch: true）：一次调用给出全部实体的框。
# 便宜（1 次调用），但实体间易串框；默认关闭，准确率优先。
BATCH_SYSTEM_PROMPT = """\
You are an object localization assistant. For each requested entity, give one
tight bounding box in the image.

Return ONLY a JSON object:
{"boxes": [{"name": "entity name from the list", "bbox_1000": [x0, y0, x1, y1]}]}

Coordinates are integers on a 0-1000 scale relative to image width/height
(x0,y0 = top-left, x1,y1 = bottom-right). Omit entities you cannot locate."""

BATCH_USER_TEMPLATE = """Locate these entities with one bounding box each. Respond with JSON only.

Entities: {names}"""


def _image_size(path: str) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as im:
        return im.size  # (W, H)


def _to_pixel_box(raw_box: list, width: int, height: int) -> Optional[list[float]]:
    if len(raw_box) != 4:
        return None
    x0 = max(0.0, min(float(raw_box[0]), 1000.0)) / 1000 * width
    y0 = max(0.0, min(float(raw_box[1]), 1000.0)) / 1000 * height
    x1 = max(0.0, min(float(raw_box[2]), 1000.0)) / 1000 * width
    y1 = max(0.0, min(float(raw_box[3]), 1000.0)) / 1000 * height
    if x1 - x0 < 2 or y1 - y0 < 2:  # QC: 丢弃零面积/退化框
        return None
    return [round(x0, 1), round(y0, 1), round(x1 - x0, 1), round(y1 - y0, 1)]


def _locate_batch(client: LLMClient, source_file: str, entities: list[dict],
                  width: int, height: int) -> dict[str, list[float]]:
    names = [e.get("name") for e in entities if e.get("name")]
    result = client.chat_json(BATCH_SYSTEM_PROMPT,
                              BATCH_USER_TEMPLATE.format(names=", ".join(names)),
                              images=[source_file])
    box_by_name: dict[str, list[float]] = {}
    for item in result.get("boxes", []):
        name = (item.get("name") or "").strip().lower()
        box = _to_pixel_box(item.get("bbox_1000") or [], width, height)
        if name and box:
            box_by_name[name] = box
    return box_by_name


def _locate_one(client: LLMClient, source_file: str, ent: dict,
                width: int, height: int) -> Optional[dict]:
    """One VLM call per entity — batch localization lets boxes bleed between
    entities; isolating each query localizes noticeably more accurately.

    返回 {"box": [x,y,w,h] 像素, "point": (x,y) 像素 | None}。point 是 VLM 指定
    的"落在物体本身上"的代表点（对被遮挡的 lake/sky 类区域至关重要）。"""
    name = (ent.get("name") or "").strip().lower()
    attrs = ent.get("attributes") or []
    user = USER_TEMPLATE.format(
        name=name,
        label=ent.get("label") or name,
        attrs=f"\nAppearance: {', '.join(attrs)}" if attrs else "",
    )
    try:
        result = client.chat_json(SYSTEM_PROMPT, user, images=[source_file])
    except Exception:
        return None  # 单实体失败不拖垮整图，该节点标记未定位
    if not result.get("found", True):
        return None
    box = _to_pixel_box(result.get("bbox_1000") or [], width, height)
    if not box:
        return None
    point = None
    raw_pt = result.get("point_1000") or []
    if len(raw_pt) == 2:
        px = max(0.0, min(float(raw_pt[0]), 1000.0)) / 1000 * width
        py = max(0.0, min(float(raw_pt[1]), 1000.0)) / 1000 * height
        point = (round(px, 1), round(py, 1))
    return {"box": box, "point": point}


@register("vlm_box_ground")
def vlm_box_ground(ctx: PipelineContext) -> PipelineContext:
    raw = ctx.state.get("raw_parse")
    if raw is None or not ctx.source_file:
        raise ValueError("vlm_box_ground requires triplets and an image file")
    entry = resolve_model(ctx.model, ctx.config.get("registry"))
    client = LLMClient(entry)
    width, height = _image_size(ctx.source_file)

    entities = raw["entities"]
    batch_mode = bool(ctx.config.get("grounding_batch"))
    if batch_mode:
        # 省钱模式：1 次调用全部实体（精度略降，见 config 注释）
        box_by_name = _locate_batch(client, ctx.source_file, entities, width, height)
    else:
        # 默认：逐实体独立定位；小线程池并行补回逐个调用的耗时
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(
                lambda ent: _locate_one(client, ctx.source_file, ent, width, height),
                entities,
            ))
        box_by_name = {
            (ent.get("name") or "").strip().lower(): r["box"]
            for ent, r in zip(entities, results) if r
        }

    grounding_by_name = {name: ImageGrounding(bbox=box)
                         for name, box in box_by_name.items()}
    grounded = _build_graph(ctx, raw, grounding_by_name)
    mode_note = ("batch mode, 1 call"
                 if batch_mode else f"per-entity localization, {len(entities)} calls")
    ctx.state["_last_summary"] = f"grounding succeeded for {grounded}/{len(ctx.graph.nodes)} objects ({mode_note})"
    ctx.state["_last_output"] = None
    return ctx


def _build_graph(ctx: PipelineContext, raw: dict,
                 grounding_by_name: dict[str, ImageGrounding]) -> int:
    """由 raw_parse + 各实体的 grounding 组装 SceneGraph（vlm/sam3 共用）。"""
    nodes: list[Node] = []
    name_to_id: dict[str, str] = {}
    for i, ent in enumerate(raw["entities"]):
        node_id = f"n{i}"
        name = (ent.get("name") or f"entity_{i}").strip().lower()
        nodes.append(Node(
            id=node_id,
            label=(ent.get("label") or name).strip().lower(),
            attributes=[a for a in ent.get("attributes", []) if a],
            confidence=float(ent.get("confidence", 1.0)),
            grounding=grounding_by_name.get(name),
        ))
        name_to_id[name] = node_id

    edges: list[Edge] = []
    for rel in raw["relations"]:
        subj = name_to_id.get(rel.get("subject", ""))
        obj = name_to_id.get(rel.get("object", ""))
        if not subj or not obj or subj == obj:
            continue
        edges.append(Edge(id=f"e{len(edges)}", subject=subj,
                          predicate=rel.get("predicate", "related to"),
                          object=obj, confidence=float(rel.get("confidence", 1.0))))

    ctx.graph = SceneGraph(
        meta=Meta(modality="image", source_file=ctx.source_file,
                  pipeline=[s.op for s in ctx.steps], model=ctx.model),
        nodes=nodes, edges=edges,
    )
    return sum(1 for n in nodes if n.grounding)


def _iou(box_a: list[float], box_b: list[float]) -> float:
    """IoU of two [x, y, w, h] boxes."""
    ax0, ay0, ax1, ay1 = box_a[0], box_a[1], box_a[0] + box_a[2], box_a[1] + box_a[3]
    bx0, by0, bx1, by1 = box_b[0], box_b[1], box_b[0] + box_b[2], box_b[1] + box_b[3]
    ix = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    iy = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = ix * iy
    union = box_a[2] * box_a[3] + box_b[2] * box_b[3] - inter
    return inter / union if union > 0 else 0.0


def _xyxy_to_xywh(box: list[float]) -> list[float]:
    return [round(box[0], 1), round(box[1], 1),
            round(box[2] - box[0], 1), round(box[3] - box[1], 1)]


@register("sam2_box_ground")
def sam2_box_ground(ctx: PipelineContext) -> PipelineContext:
    """SAM 2.1 级联 grounding：VLM 逐实体定位 → 框心作 point prompt → SAM2 精细 mask。

    不把 VLM 框直接作为 box prompt——VLM 框常截不全物体，会限定 SAM2 的分割
    范围；改用框中心作正向点提示，SAM2 自行决定物体完整 extent（multimask
    取最优）。mask 成功的节点 bbox 由 mask 外接框重新修正。
    """
    raw = ctx.state.get("raw_parse")
    if raw is None or not ctx.source_file:
        raise ValueError("sam2_box_ground requires triplets and an image file")
    import numpy as np

    from ..vision import rle as rle_codec
    from ..vision import sam2_backend

    sam2_cfg = ctx.config.get("sam2") or {}
    device = sam2_cfg.get("device", "auto")
    width, height = _image_size(ctx.source_file)
    entities = raw["entities"]

    entry = resolve_model(ctx.model, ctx.config.get("registry"))
    client = LLMClient(entry)

    # ① VLM 逐实体粗框（并行）
    with ThreadPoolExecutor(max_workers=4) as pool:
        rough = list(pool.map(
            lambda ent: _locate_one(client, ctx.source_file, ent, width, height),
            entities,
        ))

    # ② point prompt：优先用 VLM 指定的"物体表面代表点"（框中心对被遮挡的
    #    lake/sky 类区域会打到前景物上），缺失时才退回框中心；
    #    VLM 框面积作为 multimask 候选的尺度先验（防止 forest/sky 选中小碎片）
    located = [(ent, r) for ent, r in zip(entities, rough) if r]
    points = [r["point"] or (r["box"][0] + r["box"][2] / 2, r["box"][1] + r["box"][3] / 2)
              for _, r in located]
    priors = [r["box"][2] * r["box"][3] for _, r in located]
    masks = sam2_backend.segment_points(
        ctx.source_file, points, area_priors=priors, device=device,
        checkpoint_dir=sam2_cfg.get("checkpoint_dir"))

    grounding_by_name: dict[str, ImageGrounding] = {}
    masked = box_only = 0
    for (ent, r), mask in zip(located, masks):
        name = (ent.get("name") or "").strip().lower()
        if mask is not None:
            ys, xs = np.where(mask)
            tight = [round(float(xs.min()), 1), round(float(ys.min()), 1),
                     round(float(xs.max() - xs.min()), 1), round(float(ys.max() - ys.min()), 1)]
            grounding_by_name[name] = ImageGrounding(
                bbox=tight, mask_rle=rle_codec.encode_mask(mask))
            masked += 1
        else:  # mask 失败退回 VLM 框
            grounding_by_name[name] = ImageGrounding(bbox=r["box"])
            box_only += 1

    grounded = _build_graph(ctx, raw, grounding_by_name)
    ungrounded = len(ctx.graph.nodes) - grounded
    summary = f"SAM2 mask {masked}/{len(ctx.graph.nodes)} objects (point prompt + multimask best-of)"
    if box_only:
        summary += f", box-only fallback {box_only}"
    if ungrounded:
        summary += f", ungrounded {ungrounded}"
    device_used = sam2_backend.pick_device(device)
    ctx.state["_last_summary"] = summary + f" (device: {device_used})"
    ctx.state["_last_output"] = None
    return ctx


@register("sam3_cascade")
def sam3_cascade(ctx: PipelineContext) -> PipelineContext:
    """M2 阶段B：SAM3 概念分割级联（OmniSG-Design.md §4.2 step 3）。

    ① 逐 label 用 SAM3 text-prompt 得到该概念全部实例的 mask+box+score（质检
       由 score_threshold 完成）；
    ② 同 label 多实体时消歧：VLM 逐实体粗定位 bbox，与 SAM3 实例做 IoU 贪心匹配；
    ③ SAM3 找不到的实体回退 VLM bbox（无 mask，仅框）。
    """
    raw = ctx.state.get("raw_parse")
    if raw is None or not ctx.source_file:
        raise ValueError("sam3_cascade requires triplets and an image file")
    from ..vision import rle as rle_codec
    from ..vision import sam3_backend

    sam3_cfg = ctx.config.get("sam3") or {}
    score_thr = float(sam3_cfg.get("score_threshold", 0.5))
    device = sam3_cfg.get("device", "auto")
    width, height = _image_size(ctx.source_file)

    entities = raw["entities"]
    by_label: dict[str, list[dict]] = {}
    for ent in entities:
        label = (ent.get("label") or ent.get("name") or "").strip().lower()
        by_label.setdefault(label, []).append(ent)

    entry = resolve_model(ctx.model, ctx.config.get("registry"))
    client = LLMClient(entry)

    grounding_by_name: dict[str, ImageGrounding] = {}
    masked = fallback = 0

    def _assign(ent: dict, inst: dict) -> None:
        nonlocal masked
        name = (ent.get("name") or "").strip().lower()
        grounding_by_name[name] = ImageGrounding(
            bbox=_xyxy_to_xywh(inst["box"]),
            mask_rle=rle_codec.encode_mask(inst["mask"]),
        )
        masked += 1

    for label, ents in by_label.items():
        if not label:
            continue
        instances = sam3_backend.segment_concept(
            ctx.source_file, label, score_threshold=score_thr, device=device,
            checkpoint_dir=sam3_cfg.get("checkpoint_dir"))
        remaining_ents = list(ents)
        if instances:
            if len(remaining_ents) == 1:
                _assign(remaining_ents.pop(0), instances[0])
            else:
                # 多实例消歧：VLM 粗定位 → IoU 贪心匹配
                with ThreadPoolExecutor(max_workers=4) as pool:
                    rough = list(pool.map(
                        lambda e: _locate_one(client, ctx.source_file, e, width, height),
                        remaining_ents))
                pool_insts = list(instances)
                matched_ids: set[int] = set()
                for ent, r in zip(remaining_ents, rough):
                    rbox = r["box"] if r else None
                    if not rbox or not pool_insts:
                        continue
                    # 实例 dict 含 numpy mask，不能用 ==/remove（数组真值歧义）——
                    # 按下标取最优并 pop
                    best_j = max(range(len(pool_insts)),
                                 key=lambda j: _iou(rbox, _xyxy_to_xywh(pool_insts[j]["box"])))
                    if _iou(rbox, _xyxy_to_xywh(pool_insts[best_j]["box"])) >= 0.1:
                        _assign(ent, pool_insts.pop(best_j))
                        matched_ids.add(id(ent))
                remaining_ents = [e for e in remaining_ents if id(e) not in matched_ids]
                # 无粗框可匹配的实体按 score 顺序吃掉剩余实例
                while remaining_ents and pool_insts:
                    _assign(remaining_ents.pop(0), pool_insts.pop(0))
        # SAM3 没找到（或实例不够）的实体：回退 VLM bbox（无 mask）
        for ent in remaining_ents:
            r = _locate_one(client, ctx.source_file, ent, width, height)
            if r:
                name = (ent.get("name") or "").strip().lower()
                grounding_by_name[name] = ImageGrounding(bbox=r["box"])
                fallback += 1

    grounded = _build_graph(ctx, raw, grounding_by_name)
    ungrounded = len(ctx.graph.nodes) - grounded
    summary = f"SAM3 mask {masked}/{len(ctx.graph.nodes)} objects"
    if fallback:
        summary += f", VLM bbox fallback {fallback}"
    if ungrounded:
        summary += f", ungrounded {ungrounded}"
    device_used = sam3_backend.pick_device(device)
    ctx.state["_last_summary"] = summary + f" (device: {device_used})"
    ctx.state["_last_output"] = None
    return ctx
