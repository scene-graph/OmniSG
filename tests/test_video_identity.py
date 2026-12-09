import numpy as np

from omnisg.eval.video_identity import evaluate, region_iou


def _mask(x0, x1, size=20):
    m = np.zeros((size, size), bool)
    m[2:10, x0:x1] = True
    return m


def _gt():
    # two objects, three frames, objects stay in place
    return {f: {1: _mask(0, 5), 2: _mask(10, 15)} for f in (0, 5, 9)}


def _tracks(assign):
    """assign[frame] = {track_id: gt_object_id}"""
    gt = _gt()
    tracks = {}
    for f, mapping in assign.items():
        for tid, gid in mapping.items():
            tracks.setdefault(tid, {})[f] = {"mask": gt[f][gid], "bbox": None}
    return tracks


def test_perfect_tracking():
    r = evaluate(_tracks({f: {"a": 1, "b": 2} for f in (0, 5, 9)}), _gt())
    assert r["id_switches"] == 0 and r["idf1"] == 1.0
    assert r["gt_id_consistency"] == 1.0 and r["track_purity"] == 1.0


def test_identity_swap_is_counted():
    assign = {0: {"a": 1, "b": 2}, 5: {"a": 1, "b": 2}, 9: {"a": 2, "b": 1}}
    r = evaluate(_tracks(assign), _gt())
    assert r["id_switches"] == 2          # each GT object changes track once
    assert r["idf1"] < 1.0
    assert r["gt_id_consistency"] < 1.0


def test_merged_identity_lowers_track_purity():
    # one track follows object 1, then jumps to object 2
    assign = {0: {"a": 1}, 5: {"a": 1}, 9: {"a": 2}}
    r = evaluate(_tracks(assign), _gt())
    assert r["track_purity"] < 1.0


def test_unique_ids_have_no_continuity():
    tracks = {}
    for f in (0, 5, 9):
        gt = _gt()
        for gid in (1, 2):
            tracks[f"f{f}:{gid}"] = {f: {"mask": gt[f][gid], "bbox": None}}
    r = evaluate(tracks, _gt())
    assert r["id_switches"] == 4          # 2 objects x 2 frame transitions, all switch
    assert r["idf1"] < 0.5


def test_bbox_fallback_is_reported():
    gt = _gt()
    tracks = {"a": {0: {"mask": None, "bbox": [0, 2, 5, 8]}}}
    r = evaluate(tracks, {0: gt[0]})
    assert r["pred_region_kinds"] == {"bbox": 1}
    assert r["matched"] == 1


def test_missing_prediction_is_not_a_switch():
    assign = {0: {"a": 1}, 5: {}, 9: {"a": 1}}
    r = evaluate(_tracks(assign), _gt())
    assert r["id_switches"] == 0


def test_mask_shape_mismatch_raises():
    import pytest
    with pytest.raises(ValueError):
        region_iou({"mask": np.zeros((5, 5), bool)}, _mask(0, 5))
