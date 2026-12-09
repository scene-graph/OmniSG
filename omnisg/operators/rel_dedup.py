"""Relation de-redundancy (rule layer) — modality-agnostic, reused by video later.

Three rules (OmniSG-Design.md §4.2):
  1. predicate normalization via a synonym table ("is holding" → "holding");
  2. exact-duplicate removal after normalization;
  3. inverse-pair removal ("A left of B" + "B right of A" → keep the first).
An optional LLM filter layer can be added behind config later; rules run free.
"""
from __future__ import annotations

from ..core.context import PipelineContext
from ..core.registry import register

# synonym normalization: replace key with value on hit (after lowercasing /
# article stripping etc.)
_SYNONYMS = {
    "is holding": "holding", "holds": "holding",
    "is wearing": "wearing", "wears": "wearing",
    "is riding": "riding", "rides": "riding",
    "sitting on top of": "sitting on", "sits on": "sitting on",
    "standing next to": "next to", "beside": "next to", "near": "next to",
    "adjacent to": "next to",
    "on top of": "on", "atop": "on",
    "underneath": "under", "beneath": "under", "below": "under",
    "in front": "in front of",
    "at the back of": "behind",
    "is looking at": "looking at", "looks at": "looking at", "watching": "looking at",
}

# inverse pairs: when both inverse relations appear, keep only the first one
_INVERSE = {
    "left of": "right of", "right of": "left of",
    "above": "under", "under": "above",
    "in front of": "behind", "behind": "in front of",
    "holding": "held by", "held by": "holding",
    "on": "under",
}

_SYMMETRIC = {"next to", "touching", "connected to"}


def _normalize(predicate: str) -> str:
    p = " ".join((predicate or "").lower().split())
    for prefix in ("is ", "are ", "was ", "were "):
        if p.startswith(prefix) and p not in _SYNONYMS:
            p = p[len(prefix):]
    return _SYNONYMS.get(p, p)


def dedup_relations(relations: list[dict]) -> tuple[list[dict], int, int]:
    """Core de-redundancy logic (predicate normalization + duplicate/symmetric/
    inverse-relation dedup).

    Returns (kept, merged, inverse_dropped). Shared by the rel_dedup operator
    and the per-frame video SG (per_frame_sg in-frame dedup).
    """
    seen: set[tuple] = set()
    kept: list[dict] = []
    merged = inverse_dropped = 0
    for rel in relations:
        subj = (rel.get("subject") or "").strip().lower()
        obj = (rel.get("object") or "").strip().lower()
        pred = _normalize(rel.get("predicate") or "")
        if not subj or not obj or subj == obj:
            continue
        key = (subj, pred, obj)
        sym_key = (obj, pred, subj)
        inv_key = (obj, _INVERSE.get(pred), subj)
        if key in seen:
            merged += 1
            continue
        if pred in _SYMMETRIC and sym_key in seen:
            merged += 1
            continue
        if _INVERSE.get(pred) and inv_key in seen:
            inverse_dropped += 1
            continue
        seen.add(key)
        kept.append({**rel, "subject": subj, "object": obj, "predicate": pred})
    return kept, merged, inverse_dropped


@register("rel_dedup")
def rel_dedup(ctx: PipelineContext) -> PipelineContext:
    raw = ctx.state.get("raw_parse")
    if raw is None:
        raise ValueError("rel_dedup requires triplet output in ctx.state['raw_parse']")
    before = len(raw["relations"])
    kept, merged, inverse_dropped = dedup_relations(raw["relations"])
    raw["relations"] = kept
    parts = [f"dedup: {before} → {len(kept)} relations"]
    detail = []
    if merged:
        detail.append(f"merged {merged} synonym/duplicate")
    if inverse_dropped:
        detail.append(f"dropped {inverse_dropped} inverse duplicate")
    if detail:
        parts.append(" (" + ", ".join(detail) + ")")
    ctx.state["_last_summary"] = "".join(parts)
    ctx.state["_last_output"] = {"relations": kept}
    return ctx
