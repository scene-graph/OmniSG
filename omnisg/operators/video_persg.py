"""Video pipeline, step 2: per-keyframe image-based SG (M4 stage B precise route).

Each keyframe gets one independent VLM parse: entities (with coarse boxes
bbox_1000) + in-frame relations, followed by rel_dedup's rule layer for
in-frame dedup.

Precision/cost design (OmniSG-Design.md §4.3):
  - 1 VLM call per frame (triplets and coarse boxes in the same call). Coarse
    boxes are used only for cross-frame identity matching (IoU against SAM2
    propagated masks) and never enter the final grounding -- the final mask
    comes from track_associate's "precise localization at first-appearance
    frame + SAM2 propagation", so precision is unaffected by the batch coarse
    boxes;
  - per-entity precise localization (_locate_one) happens only at the frame
    where the entity first appears (see track_associate), so call count ~=
    number of entities, not frames x entities.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from ..core.context import PipelineContext
from ..core.registry import register
from ..llm import LLMClient, resolve_model
from .image_ground import _to_pixel_box
from .rel_dedup import dedup_relations

SYSTEM_PROMPT = """\
You are a scene graph parser for a single video frame.

Return ONLY a JSON object:
{
  "entities": [
    {
      "name": "unique handle, lowercase (person1, person2 for multiple instances)",
      "label": "open-vocabulary class, lowercase noun",
      "attributes": ["visible properties"],
      "bbox_1000": [x0, y0, x1, y1]
    }
  ],
  "relations": [
    {"subject": "entity name", "predicate": "verb phrase or spatial relation, lowercase",
     "object": "entity name"}
  ]
}

Rules:
- bbox_1000: one rough bounding box per entity, integers on a 0-1000 scale
  relative to frame width/height (x0,y0 top-left, x1,y1 bottom-right).
- Use STABLE entity names: the same person should get the same name in every
  frame of this video (you may be asked about other frames separately).
- relations: only what is visually evident IN THIS FRAME; prefer informative
  interactions (holding, chasing, riding) over trivial spatial ones.
- List every clearly visible salient object, even if it has no relation."""

USER_TEMPLATE = """Parse this single video frame into a scene graph. Respond with JSON only.

Frame index: {index}
Timestamp: {time}s"""


@register("per_frame_sg")
def per_frame_sg(ctx: PipelineContext) -> PipelineContext:
    keyframes = ctx.state.get("keyframes")
    info = ctx.state.get("video_info") or {}
    if not keyframes:
        raise ValueError("per_frame_sg requires keyframes (run video_keyframes first)")
    entry = resolve_model(ctx.model, ctx.config.get("registry"))
    ctx.model = entry["name"]
    client = LLMClient(entry)
    width = int(info.get("width") or 0)
    height = int(info.get("height") or 0)

    def parse_frame(kf: dict) -> dict:
        raw = client.chat_json(
            SYSTEM_PROMPT,
            USER_TEMPLATE.format(index=kf["index"], time=kf["time"]),
            images=[kf["path"]])
        entities = []
        for ent in raw.get("entities", []):
            name = (ent.get("name") or "").strip().lower()
            if not name:
                continue
            box = None
            if width and height:
                box = _to_pixel_box(ent.get("bbox_1000") or [], width, height)
            entities.append({
                "name": name,
                "label": (ent.get("label") or name).strip().lower(),
                "attributes": [a for a in ent.get("attributes", []) if a],
                "box": box,  # coarse box (pixels), only for cross-frame identity matching
            })
        relations, _, _ = dedup_relations(raw.get("relations", []))
        return {"kf": kf, "entities": entities, "relations": relations}

    # frames are mutually independent; small thread pool in parallel
    # (significantly faster against a real API)
    with ThreadPoolExecutor(max_workers=3) as pool:
        frame_graphs = list(pool.map(parse_frame, keyframes))

    ctx.state["frame_graphs"] = frame_graphs
    n_ent = sum(len(f["entities"]) for f in frame_graphs)
    n_rel = sum(len(f["relations"]) for f in frame_graphs)
    ctx.state["_last_summary"] = (
        f"per-frame parsing of {len(frame_graphs)} keyframes: {n_ent} entity observations, "
        f"{n_rel} in-frame relations total (1 call per frame + in-frame dedup)")
    ctx.state["_last_output"] = {
        "frames": [{
            "index": f["kf"]["index"], "time": f["kf"]["time"],
            "entities": [{k: v for k, v in e.items()} for e in f["entities"]],
            "relations": f["relations"],
        } for f in frame_graphs]}
    return ctx
