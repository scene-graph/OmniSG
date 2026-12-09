"""Image modality, step 3: node grounding.

M2 stage A default operator `vlm_box_ground`: call the VLM once more to draw a
bounding box for each entity (0-1000 normalized coordinates -> pixels). Usable
without any local model.

Stage B's `sam3_cascade` (SAM3 direct output + GroundingDINO fallback for fine
masks, OmniSG-Design.md §4.2) is registered here as a placeholder: replace the
implementation once the [image] dependencies are installed; swapping the ground
step's op to sam3_cascade in the pipeline YAML requires no other code changes.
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

# -- batch mode (config: grounding_batch: true): one call returns boxes for all
# entities. Cheap (1 call), but boxes easily bleed between entities; off by
# default, accuracy first.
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
    if x1 - x0 < 2 or y1 - y0 < 2:  # QC: drop zero-area / degenerate boxes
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

    Returns {"box": [x,y,w,h] in pixels, "point": (x,y) in pixels | None}. point
    is the VLM-specified representative point "on the object itself" (critical
    for occluded lake/sky-like regions)."""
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
        return None  # one failed entity must not sink the whole image; node stays ungrounded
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
        # cost-saving mode: 1 call for all entities (slightly lower accuracy, see config comment)
        box_by_name = _locate_batch(client, ctx.source_file, entities, width, height)
    else:
        # default: per-entity independent localization; a small thread pool
        # recovers the latency of one-call-per-entity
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
    """Assemble the SceneGraph from raw_parse + per-entity groundings (shared by vlm/sam3)."""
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
    """SAM 2.1 cascade grounding: VLM per-entity localization -> box center as
    point prompt -> SAM2 fine mask.

    The VLM box is NOT used directly as a box prompt -- VLM boxes often fail to
    cover the whole object and would constrain SAM2's segmentation extent;
    instead the box center serves as a positive point prompt, letting SAM2
    decide the object's full extent itself (best-of multimask). For nodes whose
    mask succeeds, the bbox is corrected to the mask's bounding box.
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

    # (1) VLM per-entity coarse boxes (in parallel)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rough = list(pool.map(
            lambda ent: _locate_one(client, ctx.source_file, ent, width, height),
            entities,
        ))

    # (2) point prompt: prefer the VLM-specified "point on the object surface"
    #    (for occluded lake/sky-like regions the box center would land on a
    #    foreground object); fall back to the box center only when missing.
    #    VLM box area serves as a scale prior for multimask candidates
    #    (prevents forest/sky from selecting a small fragment)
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
        else:  # mask failed: fall back to the VLM box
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
    """M2 stage B: SAM3 concept-segmentation cascade (OmniSG-Design.md §4.2 step 3).

    (1) Per label, SAM3 text-prompt yields mask+box+score for all instances of
        that concept (QC handled by score_threshold);
    (2) Disambiguation when one label has multiple entities: VLM per-entity
        coarse bbox, greedy IoU matching against SAM3 instances;
    (3) Entities SAM3 cannot find fall back to the VLM bbox (no mask, box only).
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
                # multi-instance disambiguation: VLM coarse localization -> greedy IoU matching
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
                    # instance dicts hold numpy masks, so ==/remove are unusable
                    # (ambiguous array truth value) -- pick best by index and pop
                    best_j = max(range(len(pool_insts)),
                                 key=lambda j: _iou(rbox, _xyxy_to_xywh(pool_insts[j]["box"])))
                    if _iou(rbox, _xyxy_to_xywh(pool_insts[best_j]["box"])) >= 0.1:
                        _assign(ent, pool_insts.pop(best_j))
                        matched_ids.add(id(ent))
                remaining_ents = [e for e in remaining_ents if id(e) not in matched_ids]
                # entities without a coarse box to match consume remaining instances in score order
                while remaining_ents and pool_insts:
                    _assign(remaining_ents.pop(0), pool_insts.pop(0))
        # entities SAM3 missed (or ran out of instances for): fall back to VLM bbox (no mask)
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
