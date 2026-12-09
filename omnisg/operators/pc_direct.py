"""Point-cloud modality, pure-VLM baseline: ONE call returns the whole 3D scene graph.

Paper baseline "GPT direct" (3D, B1): the SAME rendered views as the node-first
main line (same pc_render_views operator and global-view settings, i.e. the
triple-round view set) are sent in one call; the VLM returns objects with one
persistent name per physical object, one bbox_1000 per view where the object is
visible, and the relations between objects. No SAM3, no back-projection, no 3D
fusion, no pair views. The prompt is the video `vlm_direct_video_sg` prompt with
"keyframes in temporal order" replaced by "rendered views of one 3D scene".

Nodes carry no 3D grounding; per-view pixel boxes are written to
<pc_dir>/direct_view_boxes.json (node id -> [{view, bbox_xywh}]) for annotation.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..core.context import PipelineContext
from ..core.registry import register
from ..core.schema import Edge, Meta, Node, SceneGraph
from ..llm import LLMClient, resolve_model
from .image_ground import _image_size, _to_pixel_box

SYSTEM_PROMPT = """\
You are a scene graph parser for 3D indoor scenes. You receive rendered views of ONE
3D scene taken from different camera positions. Identify the salient objects of the
scene, give each physical object one persistent name across all views, localize it in
every view where it is visible, and give the relations between objects.

Return ONLY a JSON object:
{
  "entities": [
    {
      "name": "unique handle for this physical object across all views, lowercase (chair1, chair2 for multiple instances)",
      "label": "open-vocabulary class, lowercase noun",
      "attributes": ["visible properties: color, material, state, ..."],
      "boxes": [{"view": 0, "bbox_1000": [x0, y0, x1, y1]}]
    }
  ],
  "relations": [
    {"subject": "entity name", "predicate": "verb phrase or spatial relation, lowercase", "object": "entity name"}
  ]
}

Rules:
- Separate entity per instance; do not merge two objects into one entity. The same physical
  object keeps the same name in every view; a different object gets a different name.
- "boxes" has one entry per view in which the object is visible (view = view index given in
  the prompt). bbox_1000 is one tight box around the visible extent of that instance in that
  view; integers on a 0-1000 scale relative to image width/height, (x0, y0) = top-left,
  (x1, y1) = bottom-right.
- Only relations that are visually evident (support, contact, attachment, containment,
  spatial layout, part-of).
- Prefer informative relations over trivial ones; skip relations you are unsure about.
- Find as many nodes and relations as possible, with no more than 60 nodes and 100 relations; fewer for simple scenes."""


def _user_prompt(views: list[dict]) -> str:
    listing = "\n".join(f"- image {i + 1} = view {i} ({v['name']})" for i, v in enumerate(views))
    return ("Parse this 3D scene into a scene graph with a bounding box for every object in every view "
            f"where it is visible. The {len(views)} images are rendered views of the same scene:\n"
            f"{listing}\nRespond with JSON only.")


@register("vlm_direct_pc_sg")
def vlm_direct_pc_sg(ctx: PipelineContext) -> PipelineContext:
    views = ctx.state.get("views")
    if not views:
        raise ValueError("vlm_direct_pc_sg requires rendered views (run pc_render_views first)")
    entry = resolve_model(ctx.model, ctx.config.get("registry"))
    ctx.model = entry["name"]
    client = LLMClient(entry)
    retries = int(((ctx.config.get("pointcloud") or {}).get("direct") or {}).get("json_retry_count", 1))
    raw, last_exc = None, None
    for _ in range(retries + 1):
        try:
            raw = client.chat_json(SYSTEM_PROMPT, _user_prompt(views), images=[v["path"] for v in views])
            break
        except ValueError as exc:  # invalid JSON only; HTTP errors are not retried
            last_exc = exc
    if raw is None:
        raise RuntimeError(f"direct 3D scene graph call failed to return valid JSON: {last_exc}")

    entities = [e for e in raw.get("entities", []) if isinstance(e, dict)]
    relations = [r for r in raw.get("relations", []) if isinstance(r, dict)]
    width, height = _image_size(views[0]["path"])
    nodes, id_of, view_boxes, dropped_boxes = [], {}, {}, 0
    for ent in entities:
        name = str(ent.get("name") or "").strip().lower()
        if not name or name in id_of:
            continue
        node_id = f"n{len(nodes)}"
        boxes = []
        for b in ent.get("boxes") or []:
            v = b.get("view") if isinstance(b, dict) else None
            box = _to_pixel_box(b.get("bbox_1000") or [], width, height) if isinstance(b, dict) else None
            if not isinstance(v, int) or not 0 <= v < len(views) or not box:
                dropped_boxes += 1
                continue
            if any(x["view"] == views[v]["name"] for x in boxes):
                continue  # keep the first box per view
            boxes.append({"view": views[v]["name"], "view_index": v, "bbox_xywh": box})
        id_of[name] = node_id
        view_boxes[node_id] = boxes
        nodes.append(Node(id=node_id, track_id=name, label=str(ent.get("label") or name).strip().lower(),
                          attributes=[str(a) for a in ent.get("attributes") or [] if a]))

    edges, dropped_rel = [], 0
    for rel in relations:
        s = id_of.get(str(rel.get("subject") or "").strip().lower())
        o = id_of.get(str(rel.get("object") or "").strip().lower())
        pred = str(rel.get("predicate") or "").strip().lower()
        if not s or not o or s == o or not pred:
            dropped_rel += 1
            continue
        edges.append(Edge(id=f"e{len(edges)}", subject=s, predicate=pred, raw_predicate=pred, object=o,
                          evidence={"source": "vlm_direct"}))

    pc_dir = Path(ctx.state.get("pc_dir") or ".")
    pc_dir.mkdir(parents=True, exist_ok=True)
    (pc_dir / "direct_view_boxes.json").write_text(json.dumps(
        {"views": [{"index": i, "name": v["name"], "path": v["path"]} for i, v in enumerate(views)],
         "nodes": view_boxes}, indent=2, ensure_ascii=False))
    (pc_dir / "direct_raw_response.json").write_text(json.dumps(raw, indent=2, ensure_ascii=False))
    ctx.graph = SceneGraph(meta=Meta(modality="pointcloud", source_file=ctx.source_file,
                                     pipeline=[st.op for st in ctx.steps], model=ctx.model),
                           nodes=nodes, edges=edges)
    ctx.state["raw_parse"] = raw
    ctx.state["_last_summary"] = (
        f"single call over {len(views)} rendered views: {len(entities)} objects -> {len(nodes)} nodes "
        f"({sum(1 for b in view_boxes.values() if b)} boxed, {dropped_boxes} invalid boxes dropped), "
        f"{len(relations)} relations raw -> {len(edges)} edges ({dropped_rel} dropped)")
    ctx.state["_last_output"] = raw
    return ctx
