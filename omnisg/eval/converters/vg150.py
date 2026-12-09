"""RelTR COCO-format VG150 annotations -> OmniSG SceneGraph.

Relation endpoints are zero-based indices into each image's annotation list,
NOT global COCO annotation IDs. Keep the source annotation ordering unchanged.
COCO boxes already use original-image pixel xywh coordinates.
"""
from __future__ import annotations
import json,math,random
from collections import defaultdict
from pathlib import Path
from ...core.schema import Edge,ImageGrounding,Meta,Node,SceneGraph


def vg150_to_graphs(annotation_path,relation_path,*,split='test',sample=None,seed=42):
    data=json.loads(Path(annotation_path).read_text());relations=json.loads(Path(relation_path).read_text())
    if split not in {'train','val','test'} or split not in relations:raise ValueError('missing VG150 split')
    categories=data.get('categories');images=data.get('images');annotations=data.get('annotations')
    if not all(isinstance(v,list) for v in [categories,images,annotations]):raise ValueError('invalid COCO annotation schema')
    classes={int(c['id']):str(c['name']).strip().lower() for c in categories}
    if len(classes)!=150 or set(classes)!=set(range(1,151)):raise ValueError('expected VG150 object category IDs 1..150')
    names=relations.get('rel_categories')
    if not isinstance(names,list) or len(names)!=51:raise ValueError('expected background + 50 predicates')
    vocab={'labels':[classes[i] for i in range(1,151)],'predicates':[str(s).strip().lower() for s in names[1:]]}
    image_ids=[str(im['id']) for im in images]
    if len(set(image_ids))!=len(image_ids):raise ValueError('duplicate image IDs')
    image_by_id={str(im['id']):im for im in images};objects=defaultdict(list);annotation_ids=set()
    for ann in annotations:
        key=str(ann['image_id'])
        if key not in image_by_id:raise ValueError('annotation refers to unknown image')
        if ann['id'] in annotation_ids:raise ValueError('duplicate annotation ID')
        annotation_ids.add(ann['id']);objects[key].append(ann)
    indices=list(range(len(images)))
    if sample is not None:
        if sample<1 or sample>len(indices):raise ValueError('invalid VG150 sample size')
        indices=sorted(random.Random(seed).sample(indices,sample))
    ids=[];graphs=[];records=[]
    for index in indices:
        im=images[index];key=str(im['id']);objs=objects[key];nodes=[]
        for j,ann in enumerate(objs):
            cid=int(ann['category_id']);box=ann['bbox']
            if cid not in classes or len(box)!=4:raise ValueError(f'invalid VG150 object {key}/{j}')
            box=[float(x) for x in box]
            if not all(math.isfinite(x) for x in box) or box[2]<0 or box[3]<0:raise ValueError(f'invalid bbox {key}/{j}')
            nodes.append(Node(id=f'n{j}',label=classes[cid],grounding=ImageGrounding(bbox=box)))
        if key not in relations[split]:raise ValueError(f'missing relations for {key}')
        edges=[]
        for triple in relations[split][key]:
            if len(triple)!=3:raise ValueError('invalid relation triple')
            subject,obj,predicate=map(int,triple)
            if not 0<=subject<len(nodes) or not 0<=obj<len(nodes) or not 1<=predicate<=50:
                raise ValueError(f'invalid relation index {key}: {triple}')
            edges.append(Edge(id=f'e{len(edges)}',subject=f'n{subject}',object=f'n{obj}',predicate=vocab['predicates'][predicate-1]))
        graphs.append(SceneGraph(meta=Meta(modality='image',source_file=f'vg150/{im["file_name"]}',model='vg150-gt'),nodes=nodes,edges=edges))
        ids.append(key);records.append({'image_id':key,'filename':im['file_name'],'width':im['width'],'height':im['height'],
                                      'annotation_ids':[ann['id'] for ann in objs]})
    return ids,graphs,vocab,records
