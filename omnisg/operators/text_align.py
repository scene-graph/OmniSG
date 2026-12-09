"""Text modality, step 2: align LLM mention strings to character spans.

LLM offsets are unreliable; mention strings are re-anchored here with substring
search (exact first, then case-insensitive). A mention that cannot be aligned
leaves the node with grounding=None — the node survives, the UI degrades it.
"""
from __future__ import annotations

import re

from ..core.context import PipelineContext
from ..core.registry import register
from ..core.schema import Edge, Meta, Node, SceneGraph, TextGrounding, TextSpan


def _occurrences(text: str, needle: str) -> list[tuple[int, int]]:
    if not needle:
        return []
    spans, start = [], 0
    while (idx := text.find(needle, start)) != -1:
        spans.append((idx, idx + len(needle)))
        start = idx + 1
    if not spans:  # case-insensitive fallback
        low_text, low_needle, start = text.lower(), needle.lower(), 0
        while (idx := low_text.find(low_needle, start)) != -1:
            spans.append((idx, idx + len(needle)))
            start = idx + 1
    return spans


def _word_occurrences(text: str, needle: str) -> list[tuple[int, int]]:
    """Whole-word matches only — the fallback path must not hit inside another
    word (e.g. entity name 'cat' must not match inside 'category')."""
    if not needle or len(needle) < 2:
        return []
    return [(m.start(), m.end())
            for m in re.finditer(rf"\b{re.escape(needle)}\b", text, re.IGNORECASE)]


def _overlaps(span: tuple[int, int], claimed: list[tuple[int, int]]) -> bool:
    return any(span[0] < c[1] and c[0] < span[1] for c in claimed)


@register("span_align")
def span_align(ctx: PipelineContext) -> PipelineContext:
    text = ctx.text or ""
    raw = ctx.state.get("raw_parse")
    if raw is None:
        raise ValueError("span_align requires llm_parse output in ctx.state['raw_parse']")

    claimed: list[tuple[int, int]] = []
    nodes: list[Node] = []
    name_to_id: dict[str, str] = {}
    ground_report: list[dict] = []
    for i, ent in enumerate(raw["entities"]):
        node_id = f"n{i}"
        spans: list[TextSpan] = []
        source = "mention"
        for mention in ent.get("mentions", []):
            for occ in _occurrences(text, mention):
                if not _overlaps(occ, claimed):
                    claimed.append(occ)
                    spans.append(TextSpan(start=occ[0], end=occ[1]))
        if not spans:
            # LLM mention not found in source text (paraphrase/hallucination)
            # -> fall back to matching the entity name/label
            source = "fallback"
            for candidate in dict.fromkeys([ent.get("name"), ent.get("label")]):
                if not candidate:
                    continue
                for occ in _word_occurrences(text, candidate):
                    if not _overlaps(occ, claimed):
                        claimed.append(occ)
                        spans.append(TextSpan(start=occ[0], end=occ[1]))
                if spans:
                    break
        if not spans:
            source = "none"
        ground_report.append({
            "id": node_id,
            "label": ent.get("label") or ent.get("name"),
            "source": source,
            "mentions": ent.get("mentions", []),
            "spans": len(spans),
        })
        spans.sort(key=lambda s: s.start)
        nodes.append(Node(
            id=node_id,
            label=(ent.get("label") or ent.get("name") or f"entity_{i}").strip().lower(),
            attributes=[a for a in ent.get("attributes", []) if a],
            confidence=float(ent.get("confidence", 1.0)),
            grounding=TextGrounding(spans=spans) if spans else None,
        ))
        name_to_id[(ent.get("name") or "").strip().lower()] = node_id

    edges: list[Edge] = []
    dropped = 0
    for j, rel in enumerate(raw["relations"]):
        subj = name_to_id.get((rel.get("subject") or "").strip().lower())
        obj = name_to_id.get((rel.get("object") or "").strip().lower())
        if not subj or not obj or subj == obj:
            dropped += 1
            continue
        evidence = None
        if rel.get("evidence"):
            occ = _occurrences(text, rel["evidence"])
            if occ:
                evidence = {"text_span": {"start": occ[0][0], "end": occ[0][1]}}
        edges.append(Edge(
            id=f"e{len(edges)}",
            subject=subj,
            predicate=(rel.get("predicate") or "related to").strip().lower(),
            object=obj,
            confidence=float(rel.get("confidence", 1.0)),
            evidence=evidence,
        ))

    ctx.state["ground_report"] = ground_report
    grounded = sum(1 for n in nodes if n.grounding)
    ctx.graph = SceneGraph(
        meta=Meta(
            modality="text",
            source_file=ctx.source_file,
            pipeline=[s.op for s in ctx.steps],
            model=ctx.model,
        ),
        nodes=nodes,
        edges=edges,
    )
    summary = f"grounding succeeded for {grounded}/{len(nodes)} nodes"
    if dropped:
        summary += f", dropped {dropped} invalid relations"
    ctx.state["_last_summary"] = summary
    ctx.state["_last_output"] = None  # final graph is the job result itself
    return ctx
