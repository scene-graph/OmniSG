#!/usr/bin/env python3
"""Export VG150 COCO-format annotations to OmniSG GT graphs and vocabularies."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from omnisg.eval.converters.vg150 import vg150_to_graphs
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--annotations',default=str(ROOT/'datasets/VG150/annotations/test.json'))
    p.add_argument('--relations',default=str(ROOT/'datasets/VG150/annotations/rel.json'))
    p.add_argument('--out-dir',required=True);p.add_argument('--n',type=int,default=100);p.add_argument('--seed',type=int,default=42)
    args=p.parse_args();ids,graphs,vocab,records=vg150_to_graphs(args.annotations,args.relations,sample=args.n,seed=args.seed)
    out=Path(args.out_dir);out.mkdir(parents=True,exist_ok=True)
    for name,value in [('image_ids.json',ids),('vg150_gt.json',[g.model_dump(mode='json',exclude_none=True) for g in graphs]),('vg150_vocab.json',vocab),('vg150_annotation_index.json',records)]:
        (out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2))
    print(f'Converted {len(graphs)} images, {sum(len(g.nodes) for g in graphs)} nodes, {sum(len(g.edges) for g in graphs)} relations; 150 object/50 predicate classes.')
