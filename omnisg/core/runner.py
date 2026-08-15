"""Sequential pipeline runner with per-step records for progress display."""
from __future__ import annotations

import traceback
from typing import Callable, Optional

from .context import PipelineContext, StepRecord
from .registry import get_operator

OnStep = Callable[[PipelineContext, StepRecord], None]


def run(ctx: PipelineContext, steps: list[dict], on_step: Optional[OnStep] = None) -> PipelineContext:
    ctx.steps = [StepRecord(id=s["id"], op=s["op"]) for s in steps]
    for record in ctx.steps:
        record.status = "running"
        if on_step:
            on_step(ctx, record)
        try:
            op = get_operator(record.op)
            ctx = op(ctx)
            record.status = "done"
            record.summary = ctx.state.pop("_last_summary", None)
            record.output = ctx.state.pop("_last_output", None)
        except Exception as exc:  # surface the failing step, keep prior steps' output
            record.status = "error"
            record.error = f"{type(exc).__name__}: {exc}"
            record.output = traceback.format_exc(limit=5)
            if on_step:
                on_step(ctx, record)
            raise
        if on_step:
            on_step(ctx, record)
    return ctx
