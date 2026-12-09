"""Global detection-to-track assignment; local names never affect scores."""
from __future__ import annotations
import math
import numpy as np
from .image_ground import _iou


def matching_config(ctx):
    video = ctx.config.get('video') or {}
    cfg = dict(video.get('association') or {})
    method = cfg.get('method', 'auto')
    if method == 'auto':
        mode = ctx.state.get('frame_pipeline_mode', video.get('pipeline_mode', 'triplet_first'))
        method = 'hungarian' if mode == 'node_first' else 'legacy'
    if method not in ('hungarian', 'legacy'):
        raise ValueError(f'unknown video association method: {method}')
    if method == 'legacy' and ctx.state.get('frame_pipeline_mode') == 'node_first':
        raise ValueError('node-first requires hungarian association; local names are not stable identities')
    cfg['method'] = method
    return cfg


def match_detections(detections, tracks, reference_boxes, last_seen, fi, width, height, cfg):
    from scipy.optimize import linear_sum_assignment
    weights = np.array([cfg.get('iou_weight', .6), cfg.get('position_weight', .3),
                        cfg.get('category_weight', .1)], dtype=float)
    max_dist = float(cfg.get('max_center_distance', .2))
    threshold = float(cfg.get('min_score', .35))
    margin = float(cfg.get('ambiguity_margin', .05))
    missed = int(cfg.get('max_missed_keyframes', 2))
    if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError('association weights must be finite, nonnegative and have a positive sum')
    if not np.isfinite([max_dist, threshold, margin]).all() or max_dist <= 0 or not 0 <= threshold <= 1 or margin < 0 or missed < 0:
        raise ValueError('invalid association distance, score, ambiguity or retention settings')
    weights /= weights.sum()
    active = [t for t in tracks if fi-last_seen.get(t['uid'], -missed-2) <= missed+1
              and reference_boxes.get(t['uid']) is not None]
    scores = np.zeros((len(detections), len(active)))
    eligible = np.zeros_like(scores, dtype=bool)
    audit = []
    diag = max(math.hypot(width, height), 1.)
    for i, detection in enumerate(detections):
        box = detection.get('box')
        if box is None or len(box) != 4 or not np.isfinite(box).all() or min(box[2:]) <= 0:
            continue
        for j, track in enumerate(active):
            ref = reference_boxes[track['uid']]
            if len(ref) != 4 or not np.isfinite(ref).all() or min(ref[2:]) <= 0:
                continue
            distance = math.hypot(box[0]+box[2]/2-ref[0]-ref[2]/2,
                                  box[1]+box[3]/2-ref[1]-ref[3]/2)/diag
            overlap = _iou(box, ref)
            proximity = max(0., 1-distance/max_dist)
            category = float(detection['label'].casefold() == track['labels'].most_common(1)[0][0].casefold())
            score = float(weights @ [overlap, proximity, category])
            scores[i,j] = score
            eligible[i,j] = distance <= max_dist and score >= threshold
            audit.append(dict(detection_index=i, local_id=detection['name'], track_uid=track['uid'],
                iou=float(overlap), normalized_center_distance=distance, position_score=proximity,
                category_score=category, score=score, eligible=bool(eligible[i,j])))
    matches = {}
    gaps = {}
    ambiguous_pairs = set()
    if len(detections) and len(active):
        # Dummy columns make unmatched detections an explicit alternative.
        costs = np.full((len(detections), len(active)+len(detections)), -threshold)
        costs[:,:len(active)] = np.where(eligible, -scores, 1e6)
        rows, cols = linear_sum_assignment(costs)
        best_total = float(-costs[rows, cols].sum())
        for i, j in zip(rows, cols):
            if j >= len(active) or not eligible[i,j]:
                continue
            # Measure ambiguity only after global assignment: forbid this edge
            # and solve the complete frame again, including unmatched options.
            if margin > 0:
                alternative = costs.copy()
                alternative[i,j] = 1e6
                other_rows, other_cols = linear_sum_assignment(alternative)
                gap = max(0., best_total + float(alternative[other_rows, other_cols].sum()))
                gaps[(int(i), int(j))] = gap
                if gap < margin:
                    ambiguous_pairs.add((int(i), int(j)))
                    continue
            matches[int(i)] = active[j]['uid']
    for record in audit:
        i = record['detection_index'];j = next(j for j,t in enumerate(active) if t['uid']==record['track_uid'])
        record['global_assignment_gap'] = gaps.get((i,j))
        record['ambiguous'] = (i,j) in ambiguous_pairs
        record['matched'] = matches.get(i)==record['track_uid']
    return matches, audit
