#!/usr/bin/env python3
"""Run a JSON list of modality jobs, writing separate graphs and step logs."""
from __future__ import annotations
import argparse
import copy
from dataclasses import asdict
import json
import re
import sys
import time
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omnisg import parse, _resolve_config
from omnisg.core.planner import detect_modality
from omnisg.llm import LLMClient


class CallTrace:
    """Process-local call accounting, without saving credentials or image data."""
    def __init__(self, timeout, max_tokens, max_calls):
        self.timeout, self.max_tokens, self.max_calls = timeout, max_tokens, max_calls
        self.lock = threading.Lock()
        self.directory = None
        self.count = 0
        self.original = LLMClient._post_chat

    def install(self):
        trace = self
        def post(client, payload, timeout=None):
            with trace.lock:
                if trace.count >= trace.max_calls:
                    raise RuntimeError(f'per-job API call limit reached: {trace.max_calls}')
                trace.count += 1
                number, directory = trace.count, trace.directory
            bounded = dict(payload)
            bounded.setdefault('max_tokens', trace.max_tokens)
            start = time.monotonic()
            record = dict(number=number, model=client.entry['name'], status='started')
            try:
                response = trace.original(client, bounded, timeout or trace.timeout)
                data = response.json()
                record.update(status='done', usage=data.get('usage'),
                              choices=data.get('choices'), status_code=response.status_code)
                return response
            except Exception as exc:
                record.update(status='error', error=f'{type(exc).__name__}: {exc}')
                raise
            finally:
                record['elapsed_seconds'] = round(time.monotonic() - start, 3)
                (directory / f'call_{number:04d}.json').write_text(
                    json.dumps(record, ensure_ascii=False, indent=2))
        LLMClient._post_chat = post

    def begin(self, directory):
        self.directory = directory
        self.directory.mkdir()
        self.count = 0

    def summary(self):
        records = [json.loads(p.read_text()) for p in self.directory.glob('call_*.json')]
        usage = {}
        for record in records:
            for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
                usage[key] = usage.get(key, 0) + (record.get('usage') or {}).get(key, 0)
        return dict(api_calls=self.count, api_successes=sum(r['status']=='done' for r in records),
                    token_usage=usage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, help='JSON list of {id, modality, source, config?}')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--config', help='base YAML config; omitted means empty configuration')
    parser.add_argument('--model', default='mock', help='registry model (default: offline mock)')
    parser.add_argument('--request-timeout', type=float, default=60)
    parser.add_argument('--max-tokens', type=int, default=4096)
    parser.add_argument('--max-calls-per-job', type=int, default=150)
    args = parser.parse_args()
    if min(args.request_timeout, args.max_tokens, args.max_calls_per_job) <= 0:
        parser.error('request limits must be positive')
    trace = CallTrace(args.request_timeout, args.max_tokens, args.max_calls_per_job)
    trace.install()
    manifest = Path(args.manifest).resolve()
    jobs = json.loads(manifest.read_text())
    if not isinstance(jobs, list) or not jobs:
        parser.error('manifest must be a nonempty JSON list')
    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        parser.error('output directory must be empty; use a new directory to preserve previous results')
    output.mkdir(parents=True, exist_ok=True)
    config = _resolve_config(args.config) if args.config else {}
    rows = []
    used = set()
    for index, job in enumerate(jobs):
        identifier = str(job.get('id', f'job_{index:03d}'))
        if not re.fullmatch(r'[A-Za-z0-9_-]+', identifier) or identifier in used:
            parser.error('job ids must be unique and contain only letters, numbers, underscores or hyphens')
        used.add(identifier)
        source = str(job['source'])
        modality = job.get('modality')
        # File inputs are relative to the manifest. Explicit text remains literal.
        if modality != 'text':
            candidate = manifest.parent / source
            if candidate.exists():
                source = str(candidate.resolve())
        modality = modality or detect_modality(source)
        cfg = copy.deepcopy(config)
        for key, value in (job.get('config') or {}).items():
            if isinstance(value, dict) and isinstance(cfg.get(key), dict):
                cfg[key].update(value)
            else:
                cfg[key] = value
        directory = output / identifier
        directory.mkdir()
        trace.begin(directory / 'llm_calls')
        cfg.setdefault('pointcloud', {})['artifact_dir'] = str(directory / '3d')
        cfg.setdefault('video', {})['artifact_dir'] = str(directory / 'video')
        cfg.setdefault('image', {}).setdefault('node_first', {})['run_dir'] = str(directory / 'node_first')
        (directory / 'config.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=2))
        steps = []
        def on_step(ctx, record):
            steps.append(asdict(record))
            (directory / 'steps.json').write_text(json.dumps(steps, ensure_ascii=False, indent=2))
            print(f'{identifier} {record.id}: {record.status} {record.summary or record.error or ""}', flush=True)
        start = time.monotonic()
        row = dict(id=identifier, modality=modality, model=args.model, source=source)
        try:
            graph = parse(source, modality=modality, model=args.model, config=cfg, on_step=on_step)
            (directory / 'scene_graph.json').write_text(graph.to_json())
            row.update(status='done', nodes=len(graph.nodes), edges=len(graph.edges))
        except Exception as exc:
            row.update(status='error', error=f'{type(exc).__name__}: {exc}')
        row['elapsed_seconds'] = round(time.monotonic() - start, 3)
        row.update(trace.summary())
        rows.append(row)
        (output / 'summary.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2))
        print(json.dumps(row, ensure_ascii=False), flush=True)
    return int(any(row['status'] != 'done' for row in rows))


if __name__ == '__main__':
    raise SystemExit(main())
