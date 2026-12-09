"""Node-first image run with SAM3 TEXT-ONLY grounding (no VLM bbox given to SAM3; VLM bbox is the fallback).
Same 50 VG150 images as image_node_first_50 (SHA256 verified). No GT is read."""
import argparse, copy, hashlib, json, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omnisg import parse
from omnisg.core.registry import get_operator
from scripts.run_gqa200_node_first_batch import install_api_limits

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--config', required=True)
    ap.add_argument('--selected', required=True)
    ap.add_argument('--model', default='gpt-5.6-luna')
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    cfg0 = yaml.safe_load(Path(a.config).read_text())
    n = cfg0['image']['node_first']['sam3_grounding']
    assert n['enabled'] and n['use_box_prompt'] is False, 'config must be SAM3 on, text-only'
    cases = json.loads(Path(a.selected).read_text())
    for c in cases:
        assert hashlib.sha256(Path(c['path']).read_bytes()).hexdigest() == c['sha256'], c['image_id']
    (out / 'config_used.yaml').write_text(Path(a.config).read_text())
    (out / 'logs').mkdir(exist_ok=True)
    install_api_limits(out / 'logs', 12)
    get_operator('node_first_discovery')
    def one(c):
        sid = c['image_id']; d = out / 'runs' / f'img_{sid}'
        if (d / 'scene_graph.json').exists(): return sid, 'cached'
        cfg = copy.deepcopy(cfg0); cfg['image']['node_first']['run_dir'] = str(d)
        t = time.monotonic()
        g = parse(c['path'], model=a.model, config=cfg)
        g.to_json(str(d / 'scene_graph.json'))
        (d / 'status.json').write_text(json.dumps(dict(status='done', nodes=len(g.nodes), edges=len(g.edges), seconds=time.monotonic() - t)))
        return sid, 'done'
    errs = []
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        fs = {ex.submit(one, c): c['image_id'] for c in cases}
        for f in as_completed(fs):
            sid = fs[f]
            try: print('DONE', *f.result(), flush=True)
            except Exception as e:
                print('FAIL', sid, repr(e)[:300], flush=True)
                d = out / 'runs' / f'img_{sid}'; d.mkdir(parents=True, exist_ok=True)
                (d / 'failure.json').write_text(json.dumps(dict(error=str(e), tb=traceback.format_exc())))
                errs.append(sid)
    print('FAILED', errs, flush=True)
    sys.exit(1 if errs else 0)
main()
