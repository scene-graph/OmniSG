"""Image modality, step 4: visual-evidence relation & naming refinement.

Two modes (config: refine_batch, default false = precise mode):

- Precise mode (per pair): for each relation, crop the union region of the
  subject/object bboxes (with padding) and send it to the VLM for a zoomed-in
  close read -- re-examine the predicate (de-genericize) and give both entities
  fine-grained names in raw_label. One call per edge, small thread pool in
  parallel.
- Batch mode: full image + all draft relations in one call; saves API cost,
  slightly lower accuracy.

label always keeps the coarse category (person...); fine-grained naming goes
into node.raw_label (elderly lady...).
"""
from __future__ import annotations

import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from ..core.context import PipelineContext
from ..core.registry import register
from ..core.schema import Edge, SceneGraph
from ..llm import LLMClient, resolve_model

# ---------------------------------------------------------------- per-pair mode

PAIR_SYSTEM_PROMPT = """\
You are refining ONE relation of a scene graph using visual evidence. The image
you receive is cropped around the two entities in question; their bounding
boxes are given in the crop's pixel coordinates.

Return ONLY a JSON object:
{
  "predicate": "precise relation, lowercase verb phrase",
  "subject_fine_label": "specific name for the subject instance",
  "object_fine_label": "specific name for the object instance"
}

Rules:
- predicate: describe the actual visible interaction or spatial configuration.
  Replace generic predicates ("next to", "near") with what is really happening
  ("leaning against", "walking behind", "holding the leash of") whenever the
  image supports it; keep the draft predicate if it is already the most precise
  honest description.
- fine labels: what each specific instance is, judged from appearance
  (person → "elderly lady", dog → "golden retriever"). Concise lowercase noun
  phrase, max 5 words."""

PAIR_USER_TEMPLATE = """Refine this relation against the cropped image. Respond with JSON only.

Pair: {pair}"""


def _crop_pair(source_file: str, box_a: Optional[list], box_b: Optional[list],
               pad_ratio: float = 0.25):
    """Crop the union region of two bboxes (with padding). Returns (temp file
    path, crop origin x, y); if either bbox is missing, returns the full image
    (no crop)."""
    from PIL import Image

    with Image.open(source_file) as im:
        if not box_a or not box_b:
            return None, 0.0, 0.0
        xs = [box_a[0], box_a[0] + box_a[2], box_b[0], box_b[0] + box_b[2]]
        ys = [box_a[1], box_a[1] + box_a[3], box_b[1], box_b[1] + box_b[3]]
        pad = pad_ratio * max(max(xs) - min(xs), max(ys) - min(ys))
        x0 = max(0, min(xs) - pad)
        y0 = max(0, min(ys) - pad)
        x1 = min(im.width, max(xs) + pad)
        y1 = min(im.height, max(ys) + pad)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None, 0.0, 0.0
        crop = im.crop((int(x0), int(y0), int(x1), int(y1)))
        fd, path = tempfile.mkstemp(suffix=".png", prefix="omnisg_pair_")
        os.close(fd)
        crop.save(path)
        return path, x0, y0


def _refine_pair(client: LLMClient, graph: SceneGraph, source_file: str,
                 edge: Edge) -> Optional[dict]:
    subj = graph.node(edge.subject)
    obj = graph.node(edge.object)
    if subj is None or obj is None:
        return None
    box_s = subj.grounding.bbox if (subj.grounding and subj.grounding.type == "image_region") else None
    box_o = obj.grounding.bbox if (obj.grounding and obj.grounding.type == "image_region") else None
    crop_path, ox, oy = _crop_pair(source_file, box_s, box_o)
    image = crop_path or source_file

    def _shift(box):
        return [round(box[0] - ox, 1), round(box[1] - oy, 1), box[2], box[3]] if box else None

    pair = {
        "subject": {"label": subj.label, "bbox": _shift(box_s)},
        "object": {"label": obj.label, "bbox": _shift(box_o)},
        "draft_predicate": edge.predicate,
    }
    try:
        return client.chat_json(PAIR_SYSTEM_PROMPT,
                                PAIR_USER_TEMPLATE.format(pair=json.dumps(pair, ensure_ascii=False)),
                                images=[image])
    except Exception:
        return None  # one failed pair must not sink the whole step
    finally:
        if crop_path:
            try:
                os.unlink(crop_path)
            except OSError:
                pass


def _run_pairwise(client: LLMClient, ctx: PipelineContext) -> tuple[int, int, list[str]]:
    graph = ctx.graph
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(
            lambda e: _refine_pair(client, graph, ctx.source_file, e), graph.edges))

    refined = named = 0
    changes: list[str] = []
    fine_by_node: dict[str, str] = {}
    for edge, res in zip(graph.edges, results):
        if not res:
            continue
        pred = (res.get("predicate") or "").strip().lower()
        if pred and pred != edge.predicate:
            changes.append(f"{edge.id}: {edge.predicate} → {pred}")
            edge.predicate = pred
            refined += 1
        for node_id, key in ((edge.subject, "subject_fine_label"),
                             (edge.object, "object_fine_label")):
            fine = (res.get(key) or "").strip().lower()
            if fine and node_id not in fine_by_node:
                fine_by_node[node_id] = fine  # first name wins if node is in multiple edges
    for node in graph.nodes:
        fine = fine_by_node.get(node.id)
        if fine and fine != node.label:
            node.raw_label = fine
            named += 1
    return refined, named, changes


# ---------------------------------------------------------------- batch mode

BATCH_SYSTEM_PROMPT = """\
You are refining a draft scene graph against the actual image.

You get the image plus a draft graph: nodes (id, coarse label, bbox in pixels)
and edges (id, subject/object node ids, draft predicate). Use the boxes to
identify exactly which region each node is.

Return ONLY a JSON object:
{
  "nodes": [{"id": "n0", "fine_label": "more specific name"}],
  "edges": [{"id": "e0", "predicate": "more precise relation"}]
}

Rules:
- fine_label: what this specific instance is, judged from appearance
  (person → "elderly lady", dog → "golden retriever", car → "red pickup truck").
  Concise noun phrase, lowercase, max 5 words. Give one for EVERY node.
- predicate: describe the actual visible interaction or spatial configuration.
  Replace generic predicates ("next to", "near") with what is really happening
  whenever the image supports it; keep the draft predicate if already precise.
  Lowercase verb phrase. Give one for EVERY edge, id unchanged.
- Do not add or remove nodes/edges."""

BATCH_USER_TEMPLATE = """Refine this draft scene graph against the image. Respond with JSON only.

Image size: {width}x{height} pixels.
Draft graph:
{draft}"""


def _run_batch(client: LLMClient, ctx: PipelineContext) -> tuple[int, int, list[str]]:
    from PIL import Image

    graph = ctx.graph
    with Image.open(ctx.source_file) as im:
        width, height = im.size
    draft = {
        "nodes": [
            {"id": n.id, "label": n.label,
             "bbox": n.grounding.bbox if (n.grounding and n.grounding.type == "image_region") else None}
            for n in graph.nodes
        ],
        "edges": [
            {"id": e.id, "subject": e.subject, "object": e.object, "predicate": e.predicate}
            for e in graph.edges
        ],
    }
    result = client.chat_json(
        BATCH_SYSTEM_PROMPT,
        BATCH_USER_TEMPLATE.format(width=width, height=height,
                                   draft=json.dumps(draft, ensure_ascii=False)),
        images=[ctx.source_file],
    )
    node_by_id = {n.id: n for n in graph.nodes}
    edge_by_id = {e.id: e for e in graph.edges}
    named = refined = 0
    changes: list[str] = []
    for item in result.get("nodes", []):
        node = node_by_id.get(item.get("id"))
        fine = (item.get("fine_label") or "").strip().lower()
        if node and fine and fine != node.label:
            node.raw_label = fine
            named += 1
    for item in result.get("edges", []):
        edge = edge_by_id.get(item.get("id"))
        pred = (item.get("predicate") or "").strip().lower()
        if edge and pred and pred != edge.predicate:
            changes.append(f"{edge.id}: {edge.predicate} → {pred}")
            edge.predicate = pred
            refined += 1
    return refined, named, changes


# ---------------------------------------------------------------- operator

@register("rel_refine")
def rel_refine(ctx: PipelineContext) -> PipelineContext:
    if ctx.graph is None or not ctx.source_file:
        raise ValueError("rel_refine requires a grounded graph and the image file")
    entry = resolve_model(ctx.model, ctx.config.get("registry"))
    client = LLMClient(entry)

    batch_mode = bool(ctx.config.get("refine_batch"))
    if batch_mode:
        refined, named, changes = _run_batch(client, ctx)
        mode_note = "batch mode, 1 call"
    else:
        refined, named, changes = _run_pairwise(client, ctx)
        mode_note = f"per-pair crop refinement, {len(ctx.graph.edges)} calls"

    ctx.graph.meta.pipeline = [s.op for s in ctx.steps]
    ctx.state["_last_summary"] = (
        f"visual refinement ({mode_note}): {refined}/{len(ctx.graph.edges)} relations refined, "
        f"{named}/{len(ctx.graph.nodes)} nodes given fine-grained names"
    )
    ctx.state["_last_output"] = {"predicate_changes": changes}
    return ctx
