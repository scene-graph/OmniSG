"""Serial overview/detail discovery; SAM3 runs only after both rounds.

Four 0.3D context images are auxiliary evidence, never segmentation targets.
"""
from __future__ import annotations
import copy
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

TARGET_SYSTEM = """Inspect one TARGET image with four AUXILIARY views of the same
3D scene. The first four images are auxiliary context views; the fifth and last
image is the TARGET. Auxiliary images only help interpret shape, layout and
occlusion. Return only independently localizable physical instances directly
visible in the TARGET. Never return an instance visible only in auxiliary views.
Do not infer hidden objects, relationships, boxes or points.
The existing inventory contains UNVERIFIED first-round observations, not final
objects: SAM3 has not run. It can contain mistakes, duplicate observations, and
missed instances. Do not treat it as proof of successful localization. Find
missing instances; also return an existing physical instance when the target
provides a clearer or useful additional observation. An existing class does not
mean all instances of that class have been found. Do not suppress a candidate
merely because its label already appears in the inventory. Keep target-local
referring expressions and attributes. Inspect small, background, occluded,
wall-mounted, floor-level and container-contained objects; visible body parts
and worn items when present. Use allowed_object_labels only when supplied.
Return strict JSON:
{"target_view_id":"the supplied target ID","nodes":[{"name":"lamp1",
"label":"lamp","source_view":"the supplied target ID",
"referring_expression":"target-local description","attributes":[],
"confidence":0.8,"observation_type":"new_instance or additional_observation"}]}.
Return an empty nodes array when no target-visible instance qualifies."""


EXTRA_ROUND1_VIEWS = ('ceiling_up', 'top_down')
# Told to the VLM in the first-round discovery prompt of each extra view.
VIEW_CONTEXT = {
    'ceiling_up': ("This is a rendered view of a 3D indoor scan looking straight UP at the ceiling "
                   "from inside the room. Only the upper half of the room is rendered; everything "
                   "lower was removed so it cannot block the view. The ceiling is the background "
                   "plane and the walls appear around the image border, seen from below. Look for "
                   "ceiling-mounted and high objects such as lights, vents, smoke detectors, "
                   "sprinklers, cameras, projectors and the upper parts of tall furniture. Objects "
                   "are seen from below and the image orientation is arbitrary."),
    'top_down': ("This is a rendered view of a 3D indoor scan looking straight DOWN at the room from "
                 "above. The ceiling and everything above about half the room height were removed, "
                 "so walls and tall furniture appear cut horizontally. Objects are seen from above, "
                 "mostly as their top surfaces. White areas are holes in the scan or outside the "
                 "room. The image orientation is arbitrary."),
}


def extra_round1_specs(vertices, names):
    """Optional first-round views (z-up, metres), rendered and segmented like overviews.

    top_down: straight down from above, ceiling stripped, framed to the room footprint;
    only faces in the LOWER half of the room height are rendered (hanging lamps etc.
    would otherwise occlude the floor plan); complementary to ceiling_up.
    ceiling_up: straight up at the ceiling, ceiling KEPT; only faces in the upper half
    of the room height are rendered so furniture never occludes the ceiling.
    """
    names = list(dict.fromkeys(names))
    unknown = [n for n in names if n not in EXTRA_ROUND1_VIEWS]
    if unknown:
        raise ValueError(f'extra_round1_views must be among {EXTRA_ROUND1_VIEWS}: {unknown}')
    if not names:
        return []
    v = np.asarray(vertices, dtype=float)
    lower, upper = np.quantile(v, [.01, .99], axis=0)
    z_floor, z_top = float(np.percentile(v[:, 2], 1)), float(np.percentile(v[:, 2], 98))
    height = max(z_top-z_floor, .5)
    cx, cy = (lower[:2]+upper[:2])/2
    half = float(max(upper[0]-lower[0], upper[1]-lower[1]))/2*1.05
    specs = []
    for name in names:
        if name == 'top_down':
            fov = 60.
            z = max(z_floor+half/math.tan(math.radians(fov/2)), z_top+.1)
            specs.append({'name': name, 'pos': np.array([cx, cy, z]), 'target': np.array([cx, cy, z_floor]),
                          'discovery_role': 'round1_extra', 'fov_deg': fov,
                          'max_face_z': z_floor+.5*height, 'view_context': VIEW_CONTEXT[name]})
        else:
            fov = 90.
            cut = z_floor+.5*height
            z = min(z_top-half/math.tan(math.radians(fov/2)), cut-.1)
            specs.append({'name': name, 'pos': np.array([cx, cy, z]), 'target': np.array([cx, cy, z_top]),
                          'discovery_role': 'round1_extra', 'fov_deg': fov,
                          'keep_ceiling': True, 'min_face_z': cut, 'view_context': VIEW_CONTEXT[name]})
    return specs


def _auxiliary_check(scene, pos, target, lo, hi, clearance=.15, min_enclosure=.75, min_free_ahead=.5):
    """Geometry-only validity of a context camera (full mesh, ceiling included)."""
    import open3d as o3d
    t = lambda a: o3d.core.Tensor(np.asarray(a, np.float32))
    if np.any(pos < lo) or np.any(pos > hi):
        return 'outside_scene_bounds'
    if float(scene.compute_distance(t([pos])).numpy()[0]) < clearance:
        return 'insufficient_clearance'
    angle = np.arange(16)*2*np.pi/16
    rays = np.c_[np.repeat(pos[None], 16, 0), np.c_[np.cos(angle), np.sin(angle), np.zeros(16)]]
    if float(np.isfinite(scene.cast_rays(t(rays))['t_hit'].numpy()).mean()) < min_enclosure:
        return 'insufficient_enclosure'
    forward = (target-pos)/max(np.linalg.norm(target-pos), 1e-9)
    if float(scene.cast_rays(t([np.r_[pos, forward]]))['t_hit'].numpy()[0]) < min_free_ahead:
        return 'blocked_ahead'
    return None


def validate_auxiliary_specs(specs, vertices, faces, steps=16, max_fraction=.8, min_enclosure=.75):
    """Slide each invalid auxiliary camera toward its target until valid; drop it otherwise."""
    import open3d as o3d
    v = np.asarray(vertices, np.float32)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(v), o3d.core.Tensor(np.asarray(faces, np.uint32)))
    lo, hi = v.min(0), v.max(0)
    kept, records = [], []
    for spec in specs:
        start, target = np.asarray(spec['pos'], float), np.asarray(spec['target'], float)
        record = {'name': spec['name'], 'original_position': start.tolist(), 'status': 'dropped'}
        for fraction in np.linspace(0, max_fraction, steps+1):
            pos = start+fraction*(target-start)
            reason = _auxiliary_check(scene, pos, target, lo, hi, min_enclosure=min_enclosure)
            if fraction == 0:
                record['original_rejection'] = reason
            if reason is None:
                record.update(status='kept' if fraction == 0 else 'moved', moved_fraction=float(fraction),
                              position=pos.tolist())
                kept.append({**spec, 'pos': pos})
                break
        records.append(record)
    return kept, records


def dual_camera_specs(vertices, faces, cfg, size, render_faces):
    from ..vision.global_discovery_views import select_global_views
    detailed_cfg = {**cfg, 'method': 'quality_aware', 'top_k': 4}
    details, report, samples = select_global_views(
        vertices, faces, detailed_cfg, width=size, height=size, visibility_faces=render_faces)
    specs = []
    lower, upper = np.asarray(vertices).min(0), np.asarray(vertices).max(0)
    diagonal = float(np.linalg.norm(upper-lower))
    robust = np.quantile(vertices, [.01, .99], axis=0).mean(0)
    for role, scale, center in [('overview', .9, (lower+upper)/2), ('auxiliary', .3, robust)]:
        for i in range(4):
            az, el = 2*np.pi*i/4, np.deg2rad(58)
            radius = max(scale*diagonal, 1.)
            pos = center+radius*np.array([np.cos(az)*np.cos(el), np.sin(az)*np.cos(el), np.sin(el)])
            specs.append({'name': f'{role}_{i}', 'pos': pos, 'target': center.copy(), 'discovery_role': role})
    triple = cfg.get('method') == 'triple_round'
    aux_records = None
    if triple:
        overview_specs = [s for s in specs if s['discovery_role'] == 'overview']
        aux_candidates = [s for s in specs if s['discovery_role'] == 'auxiliary']
        aux_specs, aux_records = validate_auxiliary_specs(aux_candidates, vertices, faces)
        if not aux_specs:
            # Open or partly scanned rooms (missing walls) fail the enclosure test at every
            # position. Retry without it; bounds, clearance and free-ahead checks still apply.
            aux_specs, aux_records = validate_auxiliary_specs(
                aux_candidates, vertices, faces, min_enclosure=0.)
            for record in aux_records:
                record['enclosure_check'] = 'relaxed_no_enclosed_position'
        specs = overview_specs+aux_specs
        if not aux_specs:
            raise RuntimeError('triple discovery has no valid auxiliary (0.3D) view')
    for i, pose in enumerate(details):
        specs.append({**pose, 'name': f'detail_{i}', 'discovery_role': 'detail', 'selection_name': pose['name']})
    extras = extra_round1_specs(vertices, cfg.get('extra_round1_views') or [])
    specs.extend(extras)
    report.update(discovery_mode='triple_round' if triple else 'dual_round', overview_count=4,
                  auxiliary_count=sum(s['discovery_role'] == 'auxiliary' for s in specs),
                  auxiliary_validation=aux_records,
                  detail_count=len(details), overview_distance_scale=.9, auxiliary_distance_scale=.3,
                  round1_extra_views=[s['name'] for s in extras])
    if not details:
        raise RuntimeError(f"{report['discovery_mode']} discovery has no safe V2 target views")
    return specs, report, samples


def validate_target_response(response, target_id, allowed, round_number=2, source='dual_round_target'):
    if not isinstance(response, dict) or response.get('target_view_id') != target_id:
        raise ValueError('missing or mismatched target_view_id')
    if not isinstance(response.get('nodes'), list):
        raise ValueError('target discovery requires a nodes array')
    candidates, rejected = [], []
    for index, item in enumerate(response['nodes']):
        reason = None
        if not isinstance(item, dict):
            rejected.append({'index': index, 'reason': 'invalid_node'}); continue
        label = str(item.get('label') or '').strip().lower()
        if item.get('source_view', target_id) != target_id:
            reason = 'non_target_source_view'
        elif not label:
            reason = 'empty_label'
        elif allowed and label not in allowed:
            reason = 'label_outside_vocabulary'
        confidence = item.get('confidence', .5)
        if (isinstance(confidence, bool) or not isinstance(confidence, (int, float))
                or not math.isfinite(confidence) or not 0 <= confidence <= 1):
            reason = 'invalid_confidence'
        attributes = item.get('attributes', [])
        if not isinstance(attributes, list):
            reason = 'invalid_attributes'
        if reason:
            rejected.append({'index': index, 'reason': reason, 'raw_candidate': item}); continue
        candidates.append({'temp_id': f'round{round_number}__{target_id}__candidate_{index+1:04d}',
            'name': str(item.get('name') or f'{label}{index+1}'), 'raw_label': label,
            'referring_expression': str(item.get('referring_expression') or label),
            'attributes': [str(a) for a in attributes], 'discovery_confidence': float(confidence),
            'discovery_source': source, 'source_view': target_id,
            'observation_type': item.get('observation_type', 'new_instance')})
    return candidates, rejected


_TARGET_INTRO = """Inspect one TARGET image with four AUXILIARY views of the same
3D scene. The first four images are auxiliary context views; the fifth and last
image is the TARGET. Auxiliary images only help interpret shape, layout and
occlusion. Return only independently localizable physical instances directly
visible in the TARGET. Never return an instance visible only in auxiliary views.
"""
assert TARGET_SYSTEM.startswith(_TARGET_INTRO)


def target_system(n_context):
    """TARGET_SYSTEM for n context images (n=4 returns the original dual-round prompt)."""
    if n_context == 4:
        return TARGET_SYSTEM
    if n_context == 0:
        intro = ("Inspect one TARGET image, a rendered view of a 3D scene. Return only\n"
                 "independently localizable physical instances directly visible in the TARGET.\n")
    else:
        intro = (f"Inspect one TARGET image with {n_context} AUXILIARY views of the same\n"
                 f"3D scene. The first {n_context} images are auxiliary context views; the last\n"
                 "image is the TARGET. Auxiliary images only help interpret shape, layout and\n"
                 "occlusion. Return only independently localizable physical instances directly\n"
                 "visible in the TARGET. Never return an instance visible only in auxiliary views.\n")
    return intro+TARGET_SYSTEM[len(_TARGET_INTRO):]


def _inventory(rows, round_number):
    out = []
    for row in rows:
        if row.get('error'): continue
        for node in row['nodes']:
            out.append({'candidate_id': f"round{round_number}__{row['view']}__{node['id']}",
                'label': node['label'], 'attributes': node['attributes'],
                'description': node.get('referring_expression'), 'source_view': row['view'],
                'confidence': node['confidence'], 'status': 'unverified', 'grounding_status': 'pending_sam3'})
    return out


def _target_round(ctx, root, targets, context, inventory, round_number, source, entry, allowed, attempts, workers):
    from .pc_node_first import _nodes_from_discovery, _atomic_json
    from ..llm import LLMClient
    system = target_system(len(context))

    def process(target):
        directory = root/'views'/target['name']; directory.mkdir(parents=True, exist_ok=True)
        image_paths = [v['path'] for v in context]+[target['path']]
        request = {'task': 'target_only_supplemental_discovery', 'target_view_id': target['name'],
            'existing_nodes': inventory,
            'inventory_policy': 'unverified observations; allow clearer additional observations and same-class new instances',
            'image_order': [{'image_index': i+1, 'view_id': v['name'], 'role': 'auxiliary'} for i, v in enumerate(context)]
                           +[{'image_index': len(context)+1, 'view_id': target['name'], 'role': 'target'}]}
        if allowed: request['allowed_object_labels'] = allowed
        prompt = json.dumps(request, ensure_ascii=False, indent=2)
        records = []; candidates = []; error = None
        for _ in range(attempts):
            record = {'system_prompt': system, 'user_prompt': prompt,
                      'images': image_paths, 'raw_response': None, 'error': None}
            try:
                response = LLMClient(entry).chat_json(system, prompt, images=image_paths)
                record['raw_response'] = response
                candidates, rejected = validate_target_response(
                    response, target['name'], set(allowed), round_number, source)
                _atomic_json(directory/'01_node_discovery_rejections.json', {'rejections': rejected})
                error = None
            except Exception as exc:
                error = f'{type(exc).__name__}: {str(exc)[:500]}'
                record['error'] = error
            records.append(record)
            if error is None: break
        _atomic_json(directory/'02_detail_discovery_evidence.json', {'calls': records, 'model': entry['name'], 'provider': entry['provider']})
        _atomic_json(directory/'01_node_candidates.json', {'data': candidates})
        nodes = _nodes_from_discovery(candidates, f'pointcloud_{source}') if error is None else []
        _atomic_json(directory/'sam3_concept_queries.json', {'queries': sorted({n['label'] for n in nodes}), 'source_candidates': candidates})
        return {'view': target['name'], 'path': target['path'], 'coverage': target['coverage'],
                'nodes': nodes, 'run_dir': str(directory), 'model': entry['name'], 'error': error,
                'sam3_concepts': len({n['label'] for n in nodes}), 'model_calls': len(records),
                'discovery_round': round_number}

    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(targets)))) as pool:
        return list(pool.map(process, targets))


def run_dual_discovery(ctx):
    """dual_round: R1 overviews(+extras) -> R2 details (4 auxiliary context images).
    triple_round: R1 overviews+extras -> R2 auxiliary (0.3D) targets -> R3 details with
    auxiliary context; every target view is also a SAM3 segmentation view."""
    from .pc_node_first import pc_node_first_views, _atomic_json
    from .image_node_first import _allowed_object_labels
    from ..llm import resolve_model
    cfg = ctx.config.get('pointcloud') or {}
    triple = (cfg.get('global_discovery_view_selection') or {}).get('method') == 'triple_round'
    mode = 'triple_round' if triple else 'dual_round'
    node_cfg = cfg.get('node_first') or {}
    if (node_cfg.get('local_views') or {}).get('enabled', False):
        raise ValueError(f'{mode} requires local_views.enabled=false')
    views = ctx.state.get('views') or []
    overview = [v for v in views if v.get('discovery_role') == 'overview']
    details = [v for v in views if v.get('discovery_role') == 'detail']
    extras = [v for v in views if v.get('discovery_role') == 'round1_extra']
    auxiliary = ctx.state.get('pc_node_first_auxiliary_views') or []
    if triple:
        if len(overview) != 4 or not 1 <= len(auxiliary) <= 4 or not details:
            raise ValueError('triple discovery requires 4 overview, 1-4 auxiliary and at least 1 V2 target')
        names = {v['name'] for v in views}
        if any(v['name'] not in names for v in auxiliary):
            raise ValueError('triple discovery segments auxiliary views; they must be in views')
    elif len(overview) != 4 or len(auxiliary) != 4 or not details:
        raise ValueError('dual discovery requires 4 overview, 4 auxiliary and at least 1 V2 target')
    root = Path(ctx.state['pc_dir'])/'node_first'
    # Reuse the original first-round image discovery unchanged. The branch is
    # disabled only in the child configuration to prevent recursion.
    first = copy.copy(ctx); first.state = dict(ctx.state); first.config = copy.deepcopy(ctx.config)
    first.config['pointcloud']['global_discovery_view_selection'] = {'method': 'original'}
    first.state['views'] = overview + extras
    pc_node_first_views(first)
    results = list(first.state['pc_node_first_view_results'])
    for row in results: row['discovery_round'] = 1
    ctx.model = first.model
    _atomic_json(root/'round1_view_nodes.json', {'views': results})
    inventory = _inventory(results, 1)
    _atomic_json(root/'round1_unverified_inventory.json', {'existing_nodes': inventory})
    entry = resolve_model(ctx.model, ctx.config.get('registry'))
    image_cfg = ((ctx.config.get('image') or {}).get('node_first') or {})
    allowed = _allowed_object_labels(image_cfg)
    attempts = max(1, int((image_cfg.get('supplemental_discovery') or {}).get('retry_count', 1))+1)
    workers = int((node_cfg.get('views') or {}).get('max_workers', 2))
    rounds = [{'round': 1, 'views': [v['name'] for v in overview+extras], 'images_per_request': 1}]
    # Each pool starts only after every request of the previous round has completed.
    if triple:
        second = _target_round(ctx, root, auxiliary, [], inventory, 2, 'triple_round_auxiliary_target',
                               entry, allowed, attempts, workers)
        results.extend(second)
        inventory = inventory+_inventory(second, 2)
        _atomic_json(root/'round12_unverified_inventory.json', {'existing_nodes': inventory})
        rounds.append({'round': 2, 'views': [v['name'] for v in auxiliary], 'images_per_request': 1})
        third = _target_round(ctx, root, details, auxiliary, inventory, 3, 'triple_round_detail_target',
                              entry, allowed, attempts, workers)
        results.extend(third)
        rounds.append({'round': 3, 'views': [v['name'] for v in details], 'images_per_request': len(auxiliary)+1})
    else:
        second = _target_round(ctx, root, details, auxiliary, inventory, 2, 'dual_round_target',
                               entry, allowed, attempts, workers)
        results.extend(second)
        rounds.append({'round': 2, 'views': [v['name'] for v in details], 'images_per_request': 5})
    for row in results:
        if row.get('error'):
            ctx.state.setdefault('warnings', []).append(
                f"{mode} discovery failed for {row['view']}: {row['error']}")
    ctx.state['pc_node_first_view_results'] = results
    ctx.state['pc_node_first_selected_views'] = [r['view'] for r in results]
    ctx.state['pc_node_first_unverified_inventory'] = inventory
    calls = sum(r.get('model_calls', 0) for r in results)
    ctx.state['pc_node_first_view_model_calls'] = calls
    summary = {'mode': mode, 'rounds': rounds, 'first_round_views': len(overview)+len(extras),
        'first_round_extra_views': [v['name'] for v in extras],
        'second_round_views': len(auxiliary) if triple else len(details),
        'third_round_views': len(details) if triple else 0,
        'auxiliary_views': len(auxiliary), 'segmentation_views': len(results),
        'images_per_second_round_request': 1 if triple else 5,
        'inventory_observations': len(inventory), 'model_calls': calls,
        'node_observations': sum(len(r['nodes']) for r in results),
        'failed_views': sum(bool(r.get('error')) for r in results), 'sam3_before_last_round': False,
        'sam3_before_second_round': False}
    _atomic_json(root/'view_nodes.json', {'views': results})
    _atomic_json(root/f'{mode}_summary.json', summary)
    ctx.state['_last_summary'] = f"{mode} discovery: {summary['node_observations']} observations, {calls} calls"
    ctx.state['_last_output'] = summary
    return ctx
