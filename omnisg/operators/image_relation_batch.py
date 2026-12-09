"""Spatial grouping, enlarged pair panels, and batched relation prediction."""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from ..llm import LLMClient

RELATION_EVIDENCE_GUIDANCE = """Describe the most informative relationship directly supported by the visual evidence between the two marked instances.

Prefer specific actions, interactions, attachment, support, containment, and part-whole relationships when visibly supported. Use natural, concise predicates. When an allowed_predicates list is supplied, follow that list; otherwise you are not restricted to a predefined predicate vocabulary.

Do not infer an action, interaction, or function merely from the object categories or their usual uses.

When no such specific relation is visible but the two instances have a clear spatial arrangement in the scene, return that spatial relation, for example "next to", "beside", "in front of", "behind", "above", "below" or "facing" (a chair standing next to a table is a valid relation). Describe the arrangement of the objects in the scene, not image-plane geometry: bounding-box overlap caused by occlusion or perspective is not by itself evidence of contact or of a spatial relation.

If a specific relation already captures the connection, do not add a spatial relation that only restates their positions.

A candidate pair is not evidence that a relationship exists. Return an empty relations array when the evidence is insufficient, for example when an instance is barely visible or the spatial arrangement of the two instances cannot be determined.

Choose one natural subject-to-object direction per pair. All returned relations for that pair must use the same direction. Multiple predicates are allowed only when each adds distinct, visually supported information."""

EDGE_BATCH_SYSTEM = """Judge the directly visible relations separately for each requested pair in the numbered image panels. Each panel is an enlarged local crop; red A and blue B refer only to that panel's two instances. Never connect nodes across panels. Use visual evidence, not class priors. For each pair, choose only one natural, visually well-supported subject-to-object direction. Multiple predicates are allowed only in that chosen direction: every relation for the pair must have the same subject and object. Never also return relations in the reverse direction. Return exactly one result per requested pair_id, even when there is no relation. Ignore panels not requested in this turn. Return strict JSON: {"results":[{"pair_id":"...","relations":[{"subject":"A","predicate":"...","object":"B","confidence":0.9}]}]}. Subject and object must be A/B or the two node IDs supplied for that pair. Return an empty relations array when evidence is insufficient."""
EDGE_BATCH_SYSTEM += "\n\n" + RELATION_EVIDENCE_GUIDANCE


def union_box(task: dict) -> list[float]:
    a, b = task['bbox_a'], task['bbox_b']
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def _distance(a: dict, b: dict, diagonal: float) -> float:
    x, y = union_box(a), union_box(b)
    return math.hypot((x[0]+x[2]-y[0]-y[2])/2,
                      (x[1]+x[3]-y[1]-y[3])/2) / diagonal


def _overlap(a: dict, b: dict) -> float:
    x, y = union_box(a), union_box(b)
    intersection = max(0, min(x[2], y[2])-max(x[0], y[0])) * max(0, min(x[3], y[3])-max(x[1], y[1]))
    area = (x[2]-x[0])*(x[3]-x[1]) + (y[2]-y[0])*(y[3]-y[1]) - intersection
    return intersection / area if area > 0 else 0


def _shared(a: dict, b: dict) -> bool:
    return bool({a['node_a'], a['node_b']} & {b['node_a'], b['node_b']})


def group_tasks(tasks: list[dict], width: int, height: int, cfg: dict) -> list[list[dict]]:
    """Deterministic greedy groups; complete-link distance prevents long chains."""
    capacity = max(1, min(4, int(cfg.get('panels_per_call', 4))))
    small_capacity = max(1, min(capacity, int(cfg.get('small_panels_per_call', 2))))
    small_area = max(0.0, float(cfg.get('small_object_area_ratio', .005)))
    threshold = max(0.0, float(cfg.get('center_distance_threshold', .20)))
    diagonal = max(1.0, math.hypot(width, height))
    def small(task):
        return any((box[2]-box[0])*(box[3]-box[1]) / max(1, width*height) <= small_area
                   for box in (task['bbox_a'], task['bbox_b']))
    def compatible(a, b):
        distance = _distance(a, b, diagonal)
        return distance <= threshold or (distance <= 1.5*threshold and
                                          (_shared(a, b) or _overlap(a, b) >= .1))
    remaining = list(tasks)
    groups = []
    while remaining:
        group = [remaining.pop(0)]
        while True:
            candidates = []
            for index, task in enumerate(remaining):
                limit = small_capacity if small(task) or any(small(t) for t in group) else capacity
                if len(group) >= limit or not all(compatible(task, other) for other in group):
                    continue
                rank = (-sum(_shared(task, other) for other in group),
                        -max(_overlap(task, other) for other in group),
                        max(_distance(task, other, diagonal) for other in group), index)
                candidates.append((rank, index))
            if not candidates:
                break
            _, index = min(candidates)
            group.append(remaining.pop(index))
        groups.append(group)
    return groups


def draw_batch(source: str, tasks: list[dict], node_map: dict, cfg: dict, path: Path) -> dict:
    """Resize clean union crops first, then draw readable boxes and labels."""
    size = max(256, min(2048, int(cfg.get('panel_size', 768))))
    header = 44
    margin = max(0.0, float(cfg.get('crop_margin', .20)))
    columns = min(2, len(tasks))
    rows = math.ceil(len(tasks)/columns)
    canvas = Image.new('RGB', (columns*size, rows*size), 'white')
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 18)
    except OSError:
        font = ImageFont.load_default()
    panels = []
    with Image.open(source) as image:
        original = ImageOps.exif_transpose(image).convert('RGB')
    for index, task in enumerate(tasks):
        box = union_box(task)
        padding = max(2, margin*max(box[2]-box[0], box[3]-box[1]))
        crop_box = [max(0, math.floor(box[0]-padding)), max(0, math.floor(box[1]-padding)),
                    min(original.width, math.ceil(box[2]+padding)),
                    min(original.height, math.ceil(box[3]+padding))]
        if crop_box[2] <= crop_box[0] or crop_box[3] <= crop_box[1]:
            raise ValueError(f'invalid union crop: {task["task_id"]}')
        crop = original.crop(tuple(crop_box))
        scale = min(size/crop.width, (size-header)/crop.height)
        resized = crop.resize((max(1, round(crop.width*scale)), max(1, round(crop.height*scale))), Image.Resampling.LANCZOS)
        # Use actual per-axis resize factors to avoid rounding-induced box shifts.
        sx, sy = resized.width/crop.width, resized.height/crop.height
        ox, oy = (size-resized.width)//2, header+(size-header-resized.height)//2
        panel = Image.new('RGB', (size, size), 'white')
        panel.paste(resized, (ox, oy))
        draw = ImageDraw.Draw(panel)
        draw.text((8, 8), f'Panel {index+1} | {task["task_id"]}', fill='black', font=font)
        for key, bbox_key, marker, color in [('node_a','bbox_a','A','red'),('node_b','bbox_b','B','blue')]:
            node_id = task[key]
            x0,y0,x1,y1 = task[bbox_key]
            coords = [(x0-crop_box[0])*sx+ox,(y0-crop_box[1])*sy+oy,
                      (x1-crop_box[0])*sx+ox,(y1-crop_box[1])*sy+oy]
            draw.rectangle(coords, outline=color, width=3)
            label = f'{marker} | {node_id} | {node_map[node_id]["label"]}'
            bounds = draw.textbbox((0,0),label,font=font)
            tw,th = bounds[2]-bounds[0], bounds[3]-bounds[1]
            tx = max(0, min(coords[0], size-tw-4))
            preferred_y = coords[1]-th-6 if marker == "A" else coords[3]+4
            ty = max(header, min(preferred_y, size-th-4))
            draw.rectangle((tx,ty,tx+tw+4,ty+th+4),fill='white')
            draw.text((tx+2,ty-bounds[1]+2),label,fill=color,font=font)
        draw.rectangle((0,0,size-1,size-1),outline='gray',width=1)
        canvas.paste(panel, ((index%columns)*size, (index//columns)*size))
        panels.append({'panel_id':index+1, 'pair_id':task['task_id'],
                       'crop_bbox_xyxy':crop_box,'scale_xy':[sx,sy],
                       'panel_offset_xy':[(index%columns)*size,(index//columns)*size]})
    path.parent.mkdir(parents=True,exist_ok=True)
    canvas.save(path,format='PNG')
    return {'path':str(path),'image_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'size':list(canvas.size),'panels':panels,'renderer_version':'relation_mosaic_v1'}


def _parse_relations(row: dict, task: dict) -> list[dict]:
    relations = row.get('relations')
    if not isinstance(relations, list):
        raise ValueError('relations must be an array')
    parsed = []
    endpoints = {'A':task['node_a'], 'B':task['node_b']}
    for relation in relations:
        if not isinstance(relation, dict):
            raise ValueError('relation must be an object')
        subject = endpoints.get(relation.get('subject'), relation.get('subject'))
        obj = endpoints.get(relation.get('object'), relation.get('object'))
        if subject not in endpoints.values() or obj not in endpoints.values() or subject == obj:
            raise ValueError('invalid pair endpoint or self relation')
        predicate = relation.get('predicate')
        confidence = relation.get('confidence')
        if (not isinstance(predicate,str) or not predicate.strip() or
                isinstance(confidence,bool) or not isinstance(confidence,(int,float)) or
                not math.isfinite(confidence) or not 0 <= confidence <= 1):
            raise ValueError('invalid predicate or confidence')
        parsed.append({'subject':subject,'object':obj,'predicate_raw':predicate.strip().lower(),
                       'edge_confidence':float(confidence)})
    return parsed


def predict_batch(args: tuple[dict, dict, bool, dict]) -> dict:
    batch, entry, labels_visible, node_map = args
    tasks = {t['task_id']:t for t in batch['tasks']}
    unresolved = dict(tasks)
    results, records = {}, []
    attempts = {task_id:0 for task_id in tasks}
    errors = {}
    started = time.monotonic()
    tries = max(1,int(batch['tasks'][0].get('max_retries',2))+1)
    panel_by_pair = {p['pair_id']:p['panel_id'] for p in batch['panels']}
    for attempt in range(1,tries+1):
        request_pairs = []
        for task_id, task in unresolved.items():
            attempts[task_id] += 1
            pair = {'pair_id':task_id,'panel_id':panel_by_pair[task_id],
                    'A':task['node_a'],'B':task['node_b']}
            if labels_visible:
                pair.update(A_label=node_map[task['node_a']]['label'],B_label=node_map[task['node_b']]['label'])
            request_pairs.append(pair)
        payload = {'task':'predict_relation_batch','batch_id':batch['batch_id'],
                   'pairs':request_pairs}
        allowed = batch.get('allowed_predicates')
        system_prompt = EDGE_BATCH_SYSTEM
        if allowed:
            payload['allowed_predicates'] = allowed
            system_prompt += (" Choose predicates exactly from allowed_predicates. "
                              "Return no relations, or predicate none, for no supported relation.")
        prompt = json.dumps(payload,ensure_ascii=False,indent=2)
        record = {'attempt':attempt,'requested_pair_ids':list(unresolved),
                  'user_prompt':prompt,'system_prompt':system_prompt,'error':None}
        try:
            response = LLMClient(entry,timeout=float(batch['tasks'][0].get('timeout',60))).chat_json(
                system_prompt,prompt,images=[batch['path']])
            record['raw_response'] = response
            rows = response.get('results')
            if not isinstance(rows,list):
                raise ValueError('batch response must contain results array')
            by_id, duplicates = {}, set()
            for row in rows:
                if not isinstance(row,dict) or not isinstance(row.get('pair_id'),str):
                    raise ValueError('invalid batch result')
                pair_id = row['pair_id']
                if pair_id not in unresolved:
                    raise ValueError('unexpected pair_id in batch result')
                if pair_id in by_id:
                    duplicates.add(pair_id)
                by_id[pair_id] = row
            for task_id, task in list(unresolved.items()):
                try:
                    if task_id not in by_id or task_id in duplicates:
                        raise ValueError('missing or duplicate pair_id')
                    parsed = _parse_relations(by_id[task_id],task)
                    if allowed:
                        if any(r['predicate_raw'] not in allowed for r in parsed):
                            raise ValueError('predicate outside allowed vocabulary')
                        parsed = [r for r in parsed if r['predicate_raw'] != 'none']
                    results[task_id] = {'task_id':task_id,'batch_id':batch['batch_id'],
                        'panel_id':panel_by_pair[task_id],
                        'status':'completed_positive' if parsed else 'completed_negative',
                        'relations':parsed,'attempts':attempts[task_id],
                        'latency_seconds':round(time.monotonic()-started,4),
                        'model':entry.get('name'),'provider':entry.get('provider'),
                        'prompt':prompt,'system_prompt':system_prompt,
                        'raw_response':by_id[task_id],'error':None}
                    del unresolved[task_id]
                except (ValueError,TypeError) as exc:
                    errors[task_id] = str(exc)
            record['unresolved_errors'] = {k:errors.get(k) for k in unresolved}
        except Exception as exc:
            record['error'] = f'{type(exc).__name__}: {str(exc)[:240]}'
            errors.update({k:record['error'] for k in unresolved})
        records.append(record)
        if not unresolved:
            break
        if attempt < tries:
            time.sleep(min(2**(attempt-1),4))
    for task_id in unresolved:
        results[task_id] = {'task_id':task_id,'batch_id':batch['batch_id'],
            'panel_id':panel_by_pair[task_id],'status':'failed','relations':[],
            'attempts':attempts[task_id],'latency_seconds':round(time.monotonic()-started,4),
            'model':entry.get('name'),'provider':entry.get('provider'),
            'error':errors.get(task_id,'batch verification failed')}
    return {'results':list(results.values()),'api_calls':len(records),
            'record':{**batch,'call_records':records,'model_api_call_count':len(records)}}
