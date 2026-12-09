"""Category-independent physical evidence for unordered 3D instance pairs."""
from __future__ import annotations

import math
import numpy as np
from scipy.spatial import cKDTree


def score_instance_pairs(points, instances, config=None):
    """Return all unordered pairs sorted by physical score, without filtering.

    Surface distances use the actual supplied points, not reconstructed surfaces.
    Scores rank geometric evidence; they are not relation probabilities.
    """
    cfg = config or {}
    weights = cfg.get('weights') or {'distance': 0.5, 'overlap': 0.2, 'contact': 0.3}
    weights = {key: float(weights.get(key, 0)) for key in ('distance', 'overlap', 'contact')}
    scale_floor = float(cfg.get('size_floor_m', 0.1))
    contact_scale = float(cfg.get('contact_scale_m', 0.05))
    if (any(not math.isfinite(w) or w < 0 for w in weights.values())
            or sum(weights.values()) <= 0):
        raise ValueError('physical score weights must be finite, nonnegative, with positive sum')
    if any(not math.isfinite(x) or x <= 0 for x in (scale_floor, contact_scale)):
        raise ValueError('size_floor_m and contact_scale_m must be positive and finite')
    total = sum(weights.values())
    weights = {k: v / total for k, v in weights.items()}
    stats = []
    for i, inst in enumerate(instances):
        pts = np.asarray(points)[inst['point_idx']]
        if not len(pts) or not np.isfinite(pts).all():
            raise ValueError(f'instance {i} has no valid finite points')
        lo, hi = pts.min(0), pts.max(0)
        stats.append((pts, lo, hi, hi - lo, cKDTree(pts)))
    rows = []
    for i, (pa, la, ha, sa, ta) in enumerate(stats):
        for j in range(i + 1, len(stats)):
            pb, lb, hb, sb, tb = stats[j]
            gap = float(np.linalg.norm(np.maximum(0, np.maximum(la - hb, lb - ha))))
            # Query the smaller set against the larger tree; exact nearest distance.
            nearest = tb.query(pa, k=1)[0] if len(pa) <= len(pb) else ta.query(pb, k=1)[0]
            surface = float(np.min(nearest))
            size = max(0.5 * (float(np.linalg.norm(sa)) + float(np.linalg.norm(sb))), scale_floor)
            normalized = surface / size
            intersection = float(np.prod(np.maximum(0, np.minimum(ha, hb) - np.maximum(la, lb))))
            va, vb = float(np.prod(sa)), float(np.prod(sb))
            union = va + vb - intersection
            iou = intersection / union if union > 0 else 0.0
            containment = intersection / min(va, vb) if min(va, vb) > 0 else 0.0
            overlap = max(iou, containment)
            distance_score = math.exp(-normalized)
            contact_score = math.exp(-surface / contact_scale)
            score = (weights['distance'] * distance_score + weights['overlap'] * overlap
                     + weights['contact'] * contact_score)
            rows.append({'pair_id': f'n{i}__n{j}', 'node_a': f'n{i}', 'node_b': f'n{j}',
                         'label_a': instances[i].get('label') or instances[i].get('hint'),
                         'label_b': instances[j].get('label') or instances[j].get('hint'),
                         'aabb_distance_m': gap, 'surface_point_distance_m': surface,
                         'size_scale_m': size, 'normalized_distance': normalized,
                         'aabb_iou': iou, 'aabb_containment': containment,
                         'distance_score': distance_score, 'overlap_score': overlap,
                         'contact_score': contact_score, 'score': score})
    rows.sort(key=lambda row: (-row['score'], row['pair_id']))
    for rank, row in enumerate(rows, 1):
        row['rank'] = rank
    return {'schema_version': '1', 'weights': weights, 'size_floor_m': scale_floor,
            'contact_scale_m': contact_scale, 'pairs': rows}


def select_instance_pairs(scores, threshold=.5, top_k_per_node=None):
    """Keep thresholded per-node top-K, taking the union of both endpoints."""
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('pair threshold must be in [0,1]')
    if top_k_per_node is not None and (
            isinstance(top_k_per_node, bool) or not isinstance(top_k_per_node, int)
            or top_k_per_node < 1):
        raise ValueError('top_k_per_node must be a positive integer or null')
    rows=scores['pairs']
    eligible=sorted((r for r in rows if r['score'] >= threshold),
                    key=lambda r:(-r['score'],r['pair_id']))
    neighbors={}
    for row in eligible:
        for node in (row['node_a'],row['node_b']):
            neighbors.setdefault(node,[]).append(row['pair_id'])
    chosen_by={}
    for node,pairs in neighbors.items():
        for pair in pairs[:top_k_per_node]:
            chosen_by.setdefault(pair,[]).append(node)
    for row in rows:
        row['selected_by_nodes']=chosen_by.get(row['pair_id'],[])
        row['selected']=bool(row['selected_by_nodes'])
    scores.update(score_threshold=threshold,top_k_per_node=top_k_per_node,
                  selection_policy='union_of_endpoint_top_k',
                  threshold_qualified_pairs=len(eligible),
                  selected_pairs=sum(r['selected'] for r in rows))
    return scores
