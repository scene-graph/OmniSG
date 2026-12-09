#!/usr/bin/env python3
"""Build review mosaics and blank annotations for provenance matches."""
import csv, json, subprocess, sys, tarfile
from pathlib import Path
ROOT=Path('outputs/pc_ablation_r1only_20261116')
FIELDS='scene node_id label verdict existence category_correctness box_quality identity duplicate correct_label n_real_objects notes'.split()

def main():
    pack=ROOT/'annotation_pack'; pack.mkdir(exist_ok=True)
    annotations=[]; index=[]
    for f in sorted((ROOT/'matching').glob('*_r1_to_main.csv')):
        scene=f.name.removesuffix('_r1_to_main.csv'); d=ROOT/'r1only'/scene
        run=Path(json.loads((d/'replay_summary.json').read_text())['run_dir']); nf=run/'3d/node_first'
        with f.open(newline='') as h: rows=[r for r in csv.DictReader(h) if r['needs_review']=='True']
        target=pack/scene; target.mkdir(exist_ok=True)
        for name,source,ids in [('r1',d/'node_first/final_instances.json',{int(r['r1_id'][1:]) for r in rows}),('main',nf/'final_instances.json',{int(r['home_main_id'][1:]) for r in rows if r['home_main_id']})]:
            variant=target/f'_{name}_variant'; (variant/'node_first').mkdir(parents=True,exist_ok=True)
            data=json.loads(source.read_text()); data['instances']=[i for i in data['instances'] if i['id'] in ids]
            (variant/'node_first/final_instances.json').write_text(json.dumps(data))
            subprocess.run([sys.executable,'scripts/viz_pc_instance_views.py','--run-3d',str(run/'3d'),'--variant-dir',str(variant),'--out',str(target/name)],check=True)
        def image(kind,node):
            if not node: return ''
            matches=list((target/kind).glob(f'{int(node[1:]):03d}_*_views.jpg'))
            if len(matches)!=1: raise RuntimeError((scene,kind,node,matches))
            return str(matches[0].relative_to(pack))
        for r in rows:
            annotations.append(dict(scene=scene,node_id=r['r1_id'],label=r['r1_label']))
            index.append(dict(scene=scene,node_id=r['r1_id'],label=r['r1_label'],match_class=r['match_class'],r1_image=image('r1',r['r1_id']),main_id=r['home_main_id'],main_image=image('main',r['home_main_id'])))
    for name,fields,rows in [('nodes.csv',FIELDS,annotations),('image_index.csv',['scene','node_id','label','match_class','r1_image','main_id','main_image'],index)]:
        with (pack/name).open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    (pack/'README.md').write_text('Fill verdict in nodes.csv using the R1 image in image_index.csv. Main images are provided for comparison. Leave other columns as appropriate. Return the completed CSV as completed/nodes.csv. No AI labels are supplied.\n')
    with tarfile.open(ROOT/'annotation_pack.tar.gz','w:gz') as tar: tar.add(pack,arcname='annotation_pack')
    print('review nodes:',len(annotations),flush=True)
if __name__=='__main__': main()
