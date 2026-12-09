import cv2
import numpy as np
import pytest

from omnisg.operators.video_frames import _adaptive_indices, _candidate_grid, keyframe_budget


def test_budget_legacy_fixed():
    assert keyframe_budget({"max_frames": 8}, 19.0, 95) == 8
    assert keyframe_budget({"max_frames": 8}, 19.0, 5) == 5


CFG = {"max_frames": 16, "min_frames": 4, "seconds_per_keyframe": 8}


@pytest.mark.parametrize("dur,expect", [(19, 4), (24, 4), (48.8, 7), (52.8, 7), (80.6, 11),
                                        (90, 12), (118.8, 15), (126, 16), (600, 16), (1, 4)])
def test_budget_scales_with_duration(dur, expect):
    assert keyframe_budget(CFG, dur, 100000) == expect


def test_budget_limited_by_total_frames_and_validation():
    assert keyframe_budget(CFG, 126, 3) == 3
    with pytest.raises(ValueError):
        keyframe_budget({**CFG, "min_frames": 20}, 50, 1000)
    with pytest.raises(ValueError):
        keyframe_budget({**CFG, "seconds_per_keyframe": -1}, 50, 1000)


def test_grid_two_per_second_without_drift():
    g = _candidate_grid(2997, 29.97, 2.0)           # 100 s
    assert len(g) == 200 and g[0] == 0
    assert abs(g[-1] / 29.97 - 99.5) < 0.05          # no cumulative drift
    assert max(np.diff(g)) - min(np.diff(g)) <= 1


def test_grid_slow_video_uses_every_frame():
    assert _candidate_grid(10, 1.0, 2.0) == list(range(10))
    assert _candidate_grid(20, 2.0, 2.0) == list(range(20))


def test_grid_legacy_cap():
    assert len(_candidate_grid(1000, 25.0, None)) == 200


def _video(path, frames=60, fps=10):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 64))
    for i in range(frames):
        f = np.zeros((64, 64, 3), np.uint8)
        f[:, : max(1, i if i < 30 else 30)] = 255          # motion in first half, static later
        w.write(f)
    w.release()


def test_adaptive_indices_candidate_fps(tmp_path):
    p = tmp_path / "v.avi"; _video(p)
    idx = _adaptive_indices(str(p), 60, 4, fps=10.0, candidate_fps=2.0)
    assert idx[0] == 0 and idx == sorted(idx) and 2 <= len(idx) <= 4
    assert all(i % 5 == 0 for i in idx)                     # on the 0.5 s grid
    assert idx[-1] <= 55
    # fewer candidates than requested frames -> all candidates
    assert _adaptive_indices(str(p), 60, 50, fps=10.0, candidate_fps=2.0) == list(range(0, 60, 5))


# ------------------------------------------------------------------ novelty augmentation
def _two_scene_video(path, frames=40, fps=10):
    """Frames 0-19 show textured scene A, frames 20-39 a different textured scene B."""
    import numpy as np
    rng = np.random.default_rng(0)
    a = (rng.random((240, 320, 3)) * 255).astype('uint8')
    b = cv2.GaussianBlur((rng.random((240, 320, 3)) * 255).astype('uint8'), (3, 3), 0)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (320, 240))
    for i in range(frames):
        w.write(a if i < frames // 2 else b)
    w.release()


def test_novelty_adds_keyframe_for_unseen_scene(tmp_path):
    from omnisg.operators.video_frames import novelty_augment
    p = tmp_path / 'v.avi'
    _two_scene_video(p)
    grid = list(range(0, 40, 5))
    r = novelty_augment(str(p), [0], grid, 10, {'min_similarity': 0.2, 'method': 'orb'})
    assert [x['frame'] for x in r['added']] and all(x['frame'] >= 20 for x in r['added'])
    assert len(r['added']) == 1 and not r['uncovered']
    # same scene only: nothing added
    r2 = novelty_augment(str(p), [0, 20], grid, 10, {'min_similarity': 0.2, 'method': 'orb'})
    assert r2['added'] == [] and r2['indices'] == [0, 20]
    # cap respected
    r3 = novelty_augment(str(p), [0], grid, 1, {'min_similarity': 0.2, 'method': 'orb'})
    assert r3['added'] == [] and r3['uncovered']
    with pytest.raises(ValueError):
        novelty_augment(str(p), [0], grid, 10, {'min_similarity': 0})


def test_keyframes_step_records_novelty(tmp_path):
    from omnisg.core.context import PipelineContext
    from omnisg.operators.video_frames import video_keyframes
    p = tmp_path / 'v.avi'
    _two_scene_video(p)
    cfg = {'video': {'max_frames': 10, 'min_frames': 1, 'seconds_per_keyframe': 100, 'candidate_fps': 2,
                     'sampling': 'adaptive', 'artifact_dir': str(tmp_path / 'art'),
                     'novelty': {'enabled': True, 'min_similarity': 0.2, 'method': 'orb'}}}
    ctx = video_keyframes(PipelineContext(modality='video', source_file=str(p), config=cfg))
    frames = [k['frame'] for k in ctx.state['keyframes']]
    assert frames[0] == 0 and any(f >= 20 for f in frames)
    assert ctx.state['keyframe_budget']['novelty_added'] >= 1
    assert ctx.state['keyframe_novelty']['added']


def test_novelty_siglip_method_uses_embedding_cosine(tmp_path, monkeypatch):
    """siglip2 path with a stub embedder: scene B is orthogonal to scene A -> one keyframe added."""
    from omnisg.operators import video_frames as vf
    p = tmp_path / 'v.avi'
    _two_scene_video(p)

    def fake(frames, cfg):
        ref = frames[0].astype(float)     # frame 0 is scene A
        return np.array([[1.0, 0.0] if np.abs(f.astype(float) - ref).mean() < 20 else [0.0, 1.0]
                         for f in frames])
    monkeypatch.setattr(vf, '_siglip_embeddings', fake)
    r = vf.novelty_augment(str(p), [0], list(range(0, 40, 5)), 10, {'min_similarity': 0.85})
    assert r['method'] == 'siglip2' and len(r['added']) == 1 and r['added'][0]['frame'] >= 20
    with pytest.raises(ValueError):
        vf.novelty_augment(str(p), [0], [0], 10, {'method': 'clip'})
