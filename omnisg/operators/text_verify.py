"""Text modality, step 3: verify every span actually slices out of the source.

Alignment can only produce in-bounds spans today, but this contract check is
deliberately a separate, visible pipeline step: any future aligner (or an LLM
that starts emitting offsets directly) gets audited here, and the web progress
view reports exactly how each node was grounded (mention / fallback / none).
"""
from __future__ import annotations

from ..core.context import PipelineContext
from ..core.registry import register


def _span_ok(text: str, start: int, end: int) -> bool:
    return 0 <= start < end <= len(text) and bool(text[start:end].strip())


@register("span_verify")
def span_verify(ctx: PipelineContext) -> PipelineContext:
    if ctx.graph is None:
        raise ValueError("span_verify requires a graph produced by span_align")
    text = ctx.text or ""
    issues: list[str] = []
    total = removed = 0

    for node in ctx.graph.nodes:
        g = node.grounding
        if g is None or g.type != "text_span":
            continue
        valid = []
        for sp in g.spans:
            total += 1
            if _span_ok(text, sp.start, sp.end):
                valid.append(sp)
            else:
                removed += 1
                issues.append(f"{node.id} ({node.label}): invalid span [{sp.start},{sp.end}) removed")
        g.spans = valid
        if not valid:
            node.grounding = None
            issues.append(f"{node.id} ({node.label}): all spans invalid, node marked ungrounded")

    for edge in ctx.graph.edges:
        ev = (edge.evidence or {}).get("text_span")
        if ev and not _span_ok(text, ev.get("start", -1), ev.get("end", -1)):
            edge.evidence = None
            issues.append(f"{edge.id} ({edge.predicate}): invalid evidence span removed")

    report = ctx.state.get("ground_report", [])
    fallback = sum(1 for r in report if r["source"] == "fallback")
    ungrounded = [n.id for n in ctx.graph.nodes if n.grounding is None]

    summary = f"verified {total} spans: {total - removed} valid"
    if removed:
        summary += f", removed {removed} invalid"
    if fallback:
        summary += f"; {fallback} nodes grounded via name/label fallback matching"
    summary += f"; {len(ungrounded)} nodes ungrounded" if ungrounded else "; all nodes grounded"

    ctx.state["_last_summary"] = summary
    ctx.state["_last_output"] = {"ground_report": report, "issues": issues}
    return ctx
