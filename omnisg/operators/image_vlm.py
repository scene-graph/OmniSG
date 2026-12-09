"""Image modality, step 1: VLM open-vocabulary triplet generation.

Deliberately does NOT ask for boxes here — grounding is a separate, swappable
pipeline step (OmniSG-Design.md §4.2), so triplet quality and localization
quality can be iterated independently.
"""
from __future__ import annotations

from ..core.context import PipelineContext
from ..core.registry import register
from ..llm import LLMClient, resolve_model

SYSTEM_PROMPT = """\
You are a scene graph parser for images. Identify the salient objects and the
relations between them.

Return ONLY a JSON object:
{
  "entities": [
    {
      "name": "unique handle, lowercase (person1, person2 for multiple instances)",
      "label": "open-vocabulary class, lowercase noun",
      "attributes": ["visible properties: color, state, clothing, ..."]
    }
  ],
  "relations": [
    {"subject": "entity name", "predicate": "verb phrase or spatial relation, lowercase", "object": "entity name"}
  ]
}

Rules:
- Separate entity per instance; do not merge two people into one entity.
- Only relations that are visually evident (interactions, spatial layout, part-of).
- Prefer informative relations over trivial ones; skip relations you are unsure about.
- Find as many nodes and relations as possible, with no more than 60 nodes and 100 relations; fewer for simple images."""

USER_PROMPT = "Parse this image into a scene graph. Respond with JSON only."

@register("vlm_triplet")
def vlm_triplet(ctx: PipelineContext) -> PipelineContext:
    if not ctx.source_file:
        raise ValueError("image modality requires ctx.source_file")
    entry = resolve_model(ctx.model, ctx.config.get("registry"))
    ctx.model = entry["name"]
    client = LLMClient(entry)
    raw = client.chat_json(SYSTEM_PROMPT, USER_PROMPT, images=[ctx.source_file])
    entities = raw.get("entities", [])
    relations = raw.get("relations", [])
    ctx.state["raw_parse"] = {"entities": entities, "relations": relations}
    ctx.state["_last_summary"] = f"detected {len(entities)} objects, {len(relations)} candidate relations"
    ctx.state["_last_output"] = ctx.state["raw_parse"]
    return ctx
