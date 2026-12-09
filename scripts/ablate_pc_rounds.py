#!/usr/bin/env python3
"""Replay selected discovery rounds with the original fusion configuration."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omnisg.core.context import PipelineContext
from omnisg.operators import pc_node_first as pnf

def select_candidates(meta, arrays, views):
    return [dict(c, point_idx=arrays[c['candidate_id']].astype(np.int64))
            for c in meta if c['view'] in views]

def cached_verifier(decisions, out, hits, missing):
    def verify(ctx, pairs, cfg, out_dir):
        absent = [p for p in pairs if p['pair_id'] not in decisions]
        hits.extend(p['pair_id'] for p in pairs if p['pair_id'] in decisions)
        if absent:
            missing.extend(absent)
            out.mkdir(parents=True, exist_ok=True)
            (out / 'missing_pairs.json').write_text(json.dumps(absent, indent=2, default=str))
            raise RuntimeError(f'{len(absent)} ambiguous pairs have no cached VLM decision')
        return [decisions[p['pair_id']] for p in pairs], 0
    return verify


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('out_dir', type=Path)
    parser.add_argument('--keep-rounds', required=True)
    parser.add_argument('--mode', choices=['off'], default='off')
    parser.add_argument('--allow-new-vlm', action='store_true')
    args = parser.parse_args()
    run, out = args.run_dir, args.out_dir
    nf = run / '3d/node_first'
    config = json.loads((run / 'config.json').read_text())
    assert config['pointcloud']['node_first']['fusion'].get('core_check', True) is False, 'core_check differs from off'
    rounds = json.loads((nf / 'triple_round_summary.json').read_text())['rounds']
    keep = {int(x) for x in args.keep_rounds.split(',')}
    assert keep <= {r['round'] for r in rounds}, 'unknown round'
    views = {v for r in rounds if r['round'] in keep for v in r['views']}
    meta = json.loads((nf / 'backprojected_candidates.json').read_text())['candidates']
    with np.load(nf / 'backprojected_candidates.npz') as arrays:
        candidates = select_candidates(meta, arrays, views)
    points = np.fromfile(run / '3d/points.bin', dtype=np.float32).reshape(-1, 3).astype(np.float64)
    pairs = json.loads((nf / 'fusion_pairs.json').read_text())['pairs']
    decisions = {p['pair_id']: p['vlm_decision'] for p in pairs if 'vlm_decision' in p}
    hits, missing = [], []
    if args.allow_new_vlm:
        raise NotImplementedError('New VLM calls require a separately reviewed implementation')
    pnf._verify_ambiguous = cached_verifier(decisions, out, hits, missing)
    (out / 'node_first').mkdir(parents=True, exist_ok=True)
    ctx = PipelineContext(modality='pointcloud', config=config, state={'pc': {'points': points}, 'pc_node_first_candidates': candidates, 'pc_dir': str(out)})
    pnf.pc_node_first_fusion(ctx)
    summary = {'run_dir': str(run), 'mode': args.mode, 'keep_rounds': sorted(keep), 'views': sorted(views), 'candidates_kept': len(candidates), 'candidates_dropped': len(meta)-len(candidates), 'cached_hits': len(hits), 'missing_pairs': len(missing), **ctx.state['_last_output']}
    (out / 'replay_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))

if __name__ == '__main__':
    main()
