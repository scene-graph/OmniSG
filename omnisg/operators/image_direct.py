"""Image modality, pure-VLM baseline: ONE call returns the whole scene graph.

Paper baseline "GPT direct": image + one prompt -> entities (with bbox_1000)
+ relations. No dedup, no separate grounding, no refinement, no SAM. The prompt
is the triplet-first `vlm_triplet` prompt with a single added box field, so the
only difference from triplet-first is the absence of the downstream pipeline.
"""
from __future__ import annotations

from ..core.context import PipelineContext
from ..core.registry import register
from ..core.schema import ImageGrounding
from ..llm import LLMClient, resolve_model
from .image_ground import _build_graph, _image_size, _to_pixel_box

SYSTEM_PROMPT = """\
You are a scene graph parser for images. Identify the salient objects and the
relations between them, and localize every object.

Return ONLY a JSON object:
{
  "entities": [
    {
      "name": "unique handle, lowercase (person1, person2 for multiple instances)",
      "label": "open-vocabulary class, lowercase noun",
      "attributes": ["visible properties: color, state, clothing, ..."],
      "bbox_1000": [x0, y0, x1, y1]
    }
  ],
  "relations": [
    {"subject": "entity name", "predicate": "verb phrase or spatial relation, lowercase", "object": "entity name"}
  ]
}

Rules:
- Separate entity per instance; do not merge two people into one entity.
- bbox_1000 is one tight box around the visible extent of that instance;
  coordinates are integers on a 0-1000 scale relative to image width/height,
  (x0, y0) = top-left, (x1, y1) = bottom-right.
- Only relations that are visually evident (interactions, spatial layout, part-of).
- Prefer informative relations over trivial ones; skip relations you are unsure about.
- Find as many nodes and relations as possible, with no more than 60 nodes and 100 relations; fewer for simple images."""

USER_PROMPT = "Parse this image into a scene graph with a bounding box for every object. Respond with JSON only."


@register("vlm_direct_sg")
def vlm_direct_sg(ctx: PipelineContext) -> PipelineContext:
    if not ctx.source_file:
        raise ValueError("image modality requires ctx.source_file")
    entry = resolve_model(ctx.model, ctx.config.get("registry"))
    ctx.model = entry["name"]
    client = LLMClient(entry)
    retries = int((ctx.config.get("image") or {}).get("direct", {}).get("json_retry_count", 1))
    last_exc: Exception | None = None
    raw = None
    for _ in range(retries + 1):
        try:
            raw = client.chat_json(SYSTEM_PROMPT, USER_PROMPT, images=[ctx.source_file])
            break
        except ValueError as exc:  # JSONDecodeError subclasses ValueError; HTTP errors are not retried
            last_exc = exc
    if raw is None:
        raise RuntimeError(f"direct scene graph call failed to return valid JSON: {last_exc}")

    entities = [e for e in raw.get("entities", []) if isinstance(e, dict)]
    relations = [r for r in raw.get("relations", []) if isinstance(r, dict)]
    width, height = _image_size(ctx.source_file)
    grounding_by_name = {}
    for ent in entities:
        name = (ent.get("name") or "").strip().lower()
        box = _to_pixel_box(ent.get("bbox_1000") or [], width, height)
        if name and box and name not in grounding_by_name:
            grounding_by_name[name] = ImageGrounding(bbox=box)
    parse = {"entities": entities, "relations": relations}
    ctx.state["raw_parse"] = parse
    grounded = _build_graph(ctx, parse, grounding_by_name)
    ctx.state["_last_summary"] = (f"single call: {len(entities)} objects ({grounded} with valid box), "
                                  f"{len(relations)} relations raw, {len(ctx.graph.edges)} kept")
    ctx.state["_last_output"] = parse
    return ctx
