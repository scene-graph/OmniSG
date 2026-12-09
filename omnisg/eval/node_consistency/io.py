"""Read only prediction graphs and explicit manifests, never GT files."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def write_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    temp.replace(path)


def resolve_file(value,bases=()):
    if not value:return None
    p=Path(value).expanduser()
    candidates=[p] if p.is_absolute() else [Path(b)/p for b in bases]+[p]
    for candidate in candidates:
        if candidate.is_file():return candidate.resolve()
    return None


def read_scenes(predictions,images_root=None,artifacts_root=None):
    source=Path(predictions).expanduser().resolve()
    def is_gt(path):
        name=path.stem.lower()
        return name in ['gt','ground_truth'] or name.startswith(('gt_','ground_truth_'))
    if source.is_file() and is_gt(source):raise ValueError('GT inputs are not evaluation predictions')
    def graph_file(directory):
        for name in ['sg.json','scene_graph.json','08_scene_graph.json']:
            if (directory/name).is_file():return directory/name
        return None
    if source.is_dir():
        own=graph_file(source)
        files=[own] if own else [p for d in sorted(source.iterdir()) if d.is_dir() and (p:=graph_file(d))]
        if not files:raise ValueError('no prediction graph found; supply an explicit scenes manifest')
        entries=[{'predictions':str(f)} for f in files]
    else:
        data=json.loads(source.read_text())
        if isinstance(data,dict) and 'scenes' in data:
            entries=data['scenes']
        elif isinstance(data,dict) and ('nodes' in data or 'data' in data):
            entries=[{'predictions':str(source)}]
        else:raise ValueError('expected SceneGraph JSON or {"scenes": [...]} manifest')
    scenes=[];seen=set()
    for entry in entries:
        path=resolve_file(entry.get('predictions'),[source.parent])
        if path is None:raise FileNotFoundError(entry.get('predictions'))
        if is_gt(path):raise ValueError('GT inputs are not evaluation predictions')
        graph=json.loads(path.read_text())
        if 'nodes' not in graph and isinstance(graph.get('data'),dict):graph=graph['data']
        modality=graph.get('meta',{}).get('modality')
        if modality not in ['image','video','pointcloud']:
            raise ValueError(f'unsupported modality {modality!r} in {path}')
        if not isinstance(graph.get('nodes'),list):raise ValueError('prediction nodes must be a list')
        ids=[n.get('id') for n in graph['nodes']]
        if any(not isinstance(i,str) or not i for i in ids) or len(set(ids))!=len(ids):
            raise ValueError(f'invalid/duplicate node IDs in {path}')
        original=Path(graph.get('meta',{}).get('source_file') or path)
        physical=original.parent.name if modality=='pointcloud' else original.stem
        scene_id=entry.get('scene_id') or physical or path.parent.name
        if scene_id in seen:raise ValueError('duplicate scene_id; give distinct IDs in an explicit manifest')
        seen.add(scene_id)
        def root_value(key,override):
            v=entry.get(key,override)
            if not v:return None
            p=Path(v).expanduser()
            if not p.is_absolute():p=source.parent/p if entry.get(key) else Path.cwd()/p
            return str(p.resolve())
        scenes.append({'scene_id':scene_id,'physical_scene_id':physical,'modality':modality,
            'prediction_path':str(path),'prediction_sha256':digest(path),'graph':graph,
            'images_root':root_value('images_root',images_root),
            'artifacts_root':root_value('artifacts_root',artifacts_root)})
    return scenes
