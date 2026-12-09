"""Text modality, step 1: LLM structured parse.

Key design (OmniSG-Design.md §4.1): the LLM returns *verbatim mention strings*,
never character offsets — models copy text far more reliably than they count.
Offsets are computed by the span_align operator.
"""
from __future__ import annotations

from ..core.context import PipelineContext
from ..core.registry import register
from ..llm import LLMClient, resolve_model

SYSTEM_PROMPT = """\
You are a scene graph parser. Extract entities and relations from the user's text.

Return ONLY a JSON object with this exact shape:
{
  "entities": [
    {
      "name": "unique short handle, lowercase",
      "label": "open-vocabulary class, lowercase noun (e.g. person, car, park)",
      "attributes": ["adjectives or properties mentioned in the text"],
      "mentions": ["every verbatim substring of the source text that refers to this entity, copied EXACTLY, including case"]
    }
  ],
  "relations": [
    {
      "subject": "entity name",
      "predicate": "normalized verb phrase, lowercase, base form (e.g. holding, sitting on, next to)",
      "object": "entity name",
      "evidence": "the verbatim substring of the source text expressing this relation, or null"
    }
  ]
}

Rules:
- Merge coreferent mentions ("the man ... he ...") into ONE entity with multiple mentions.
- mentions and evidence MUST be exact copies of substrings from the source text.
- Do not invent entities or relations that are not stated or directly implied.
- Every entity should appear in at least one relation when possible."""

USER_TEMPLATE = """Parse the following text into a scene graph. Respond with JSON only.

---
{text}"""


@register("llm_parse")
def llm_parse(ctx: PipelineContext) -> PipelineContext:
    if not ctx.text:
        raise ValueError("text modality requires ctx.text")
    entry = resolve_model(ctx.model, ctx.config.get("registry"))
    ctx.model = entry["name"]  # record the resolved name for meta/provenance
    client = LLMClient(entry)
    raw = client.chat_json(SYSTEM_PROMPT, USER_TEMPLATE.format(text=ctx.text))
    entities = raw.get("entities", [])
    relations = raw.get("relations", [])
    ctx.state["raw_parse"] = {"entities": entities, "relations": relations}
    ctx.state["_last_summary"] = f"extracted {len(entities)} entities, {len(relations)} relations"
    ctx.state["_last_output"] = ctx.state["raw_parse"]
    return ctx
