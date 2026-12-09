"""Sequential pipeline runner with per-step records for progress display."""
from __future__ import annotations

import traceback
import json
import os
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
            runtime = ctx.state.get("node_first_runtime")
            if runtime:
                manifest_path = os.path.join(runtime["run_dir"], "manifest.json")
                try:
                    with open(manifest_path, encoding="utf-8") as f:
                        manifest = json.load(f)
                    failed = list(manifest.get("failed_stages", []))
                    if record.id not in failed:
                        failed.append(record.id)
                    manifest["failed_stages"] = failed
                    tmp_path = manifest_path + f".tmp-{os.getpid()}"
                    with open(tmp_path, "w", encoding="utf-8") as f:
                        json.dump(manifest, f, ensure_ascii=False, indent=2, sort_keys=True)
                    os.replace(tmp_path, manifest_path)
                except Exception:
                    pass
            if on_step:
                on_step(ctx, record)
            raise
        if on_step:
            on_step(ctx, record)
    return ctx
