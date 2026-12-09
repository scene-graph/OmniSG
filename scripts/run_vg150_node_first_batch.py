#!/usr/bin/env python3
"""VG150 test: VLM node-first discovery/grounding + RelateAnything relations."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_gqa200_node_first_batch import main
if __name__=='__main__':
    if '--dataset' not in sys.argv:sys.argv.extend(['--dataset','vg150'])
    if '--image-root' not in sys.argv:sys.argv.extend(['--image-root',str(ROOT/'datasets/VG150/images_test')])
    if '--relation-backend' not in sys.argv:sys.argv.extend(['--relation-backend','relate_anything'])
    sys.argv.append('--no-mapper')
    raise SystemExit(main())
