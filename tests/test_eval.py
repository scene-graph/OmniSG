"""M3 evaluation module tests: matcher / metrics / evaluate end-to-end."""
import pytest

from omnisg.eval import evaluate
from omnisg.eval.matcher import LabelMatcher
from omnisg.eval.metrics import _box_iou, _span_iou


def test_matcher_exact_mode():
    m = LabelMatcher("exact")
    assert m.match("Person", "person")
    assert m.match("pigeons", "pigeon")  # naive singular/plural
    assert not m.match("man", "person")  # no cross-word matching under exact


def test_matcher_synset_mode():
    m = LabelMatcher("synset")
    if m.mode != "synset":
        pytest.skip("WordNet unavailable, synset mode degraded")
    assert m.match("man", "person")      # 2-hop hypernym
    assert m.match("car", "automobile")  # same synset
    assert not m.match("cat", "dog")     # sibling words must not match


def test_box_iou():
    assert _box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert _box_iou([0, 0, 10, 10], [20, 20, 5, 5]) == 0.0
    assert abs(_box_iou([0, 0, 10, 10], [5, 0, 10, 10]) - 1 / 3) < 1e-6


def test_span_iou():
    assert _span_iou([{"start": 0, "end": 10}], [{"start": 0, "end": 10}]) == 1.0
    assert _span_iou([{"start": 0, "end": 10}], [{"start": 5, "end": 15}]) == pytest.approx(1 / 3)


def test_evaluate_on_examples():
    """Text sample from examples/eval/{gold,pred}.json: a designed half-right/half-wrong example.
    (The example files are now [text, video] arrays; this test uses only the text sample.)"""
    import json

    gold_text = json.load(open("examples/eval/gold.json"))[0]
    pred_text = json.load(open("examples/eval/pred.json"))[0]
    report = evaluate(pred_text, gold_text, protocols=["phrase"], match="synset")
    phrase = report["protocols"]["phrase"]
    other = report["other"]
    # GT has 3 relations: feeding hits (woman~girl, pigeons~pigeon);
    # next to vs standing near differ in predicate: pair matched but predicate wrong;
    # dog waiting beside entirely missing (no dog in pred) -> Recall@all = 1/3
    assert other["gt_triplets"] == 3
    assert phrase["recall"]["all"] == pytest.approx(1 / 3, abs=1e-4)
    assert phrase["ng_recall"]["all"] == pytest.approx(1 / 3, abs=1e-4)
    # A@K: even given the pair, only the feeding predicate is correct -> 1/3
    assert phrase["topk_accuracy"]["all"] == pytest.approx(1 / 3, abs=1e-4)
    # subject/object pairing succeeds for 2 pairs (feeding and next to), 1 predicate correct -> acc 0.5
    assert other["predicate_pairs"] == 2
    assert other["predicate_accuracy"] == pytest.approx(0.5, abs=1e-4)
    # Nodes: 3 of 4 pred nodes can pair with GT (woman/pigeons/fountain), GT has 4
    assert other["node_precision"] == pytest.approx(3 / 4, abs=1e-4)
    assert other["node_recall"] == pytest.approx(3 / 4, abs=1e-4)
    # grounding: 2 of 3 pairs have identical spans, 1 pair (fountain) overlaps partially
    assert other["grounding_evaluated"] == 3
    assert other["grounding_mean_iou"] is not None and 0.5 < other["grounding_mean_iou"] < 1.0
    assert report["config"]["match_mode"] in ("synset", "exact")


def test_evaluate_metrics_subset():
    report = evaluate("examples/eval/pred.json", "examples/eval/gold.json",
                      protocols=["phrase"], triplet_metrics=["recall"],
                      other_metrics=[], match="exact")
    assert "recall" in report["protocols"]["phrase"]
    assert "ng_recall" not in report["protocols"]["phrase"]
    assert "predicate_accuracy" not in report["other"]


def test_evaluate_perfect_prediction():
    report = evaluate("examples/eval/gold.json", "examples/eval/gold.json",
                      protocols=["phrase", "sgcls", "predcls"], match="exact")
    for proto in ["phrase", "sgcls", "predcls"]:
        entry = report["protocols"][proto]
        assert entry["recall"]["all"] == 1.0
        assert entry["ng_recall"]["all"] == 1.0
        assert entry["topk_accuracy"]["all"] == 1.0
        assert entry["mean_recall"]["all"] == 1.0
    assert report["other"]["predicate_accuracy"] == 1.0
    assert report["other"]["node_f1"] == 1.0
    assert report["other"]["grounding_mean_iou"] == 1.0


def _mini_graph(labels, edges, boxes=None):
    """Quick graph builder: labels=[l0,l1..], edges=[(si,pred,oi)], boxes aligned with labels."""
    nodes = []
    for i, lab in enumerate(labels):
        g = None
        if boxes:
            g = {"type": "image_region", "bbox": boxes[i]}
        nodes.append({"id": f"n{i}", "label": lab, "grounding": g})
    return {
        "meta": {"modality": "image"},
        "nodes": nodes,
        "edges": [{"id": f"e{j}", "subject": f"n{s}", "predicate": p,
                   "object": f"n{o}", "confidence": 0.9}
                  for j, (s, p, o) in enumerate(edges)],
    }


def test_protocol_predcls_vs_sgcls():
    """Same boxes, wrong classes, correct predicate: PredCls full score, SGCls counts it wrong."""
    boxes = [[0, 0, 50, 50], [100, 100, 40, 40]]
    gt = _mini_graph(["person", "chair"], [(0, "sitting on", 1)], boxes)
    pred = _mini_graph(["dog", "table"], [(0, "sitting on", 1)], boxes)  # all classes wrong
    r = evaluate(pred, gt, protocols=["predcls", "sgcls"], match="closed",
                 other_metrics=[])
    assert r["protocols"]["predcls"]["recall"]["all"] == 1.0  # judges predicate only
    assert r["protocols"]["sgcls"]["recall"]["all"] == 0.0    # classes must also be correct


def test_protocol_sgdet_iou_constraint():
    """All labels correct but boxes drift beyond IoU 0.5: phrase hits, SGDet does not."""
    gt = _mini_graph(["person", "chair"], [(0, "sitting on", 1)],
                     [[0, 0, 50, 50], [100, 100, 40, 40]])
    pred = _mini_graph(["person", "chair"], [(0, "sitting on", 1)],
                       [[200, 200, 50, 50], [300, 300, 40, 40]])  # boxes fully drifted
    r = evaluate(pred, gt, protocols=["phrase", "sgdet"], match="closed",
                 other_metrics=[])
    assert r["protocols"]["phrase"]["recall"]["all"] == 1.0
    assert r["protocols"]["sgdet"]["recall"]["all"] == 0.0


def test_graph_constraint_vs_ng():
    """Two predicates predicted for the same pair: graph constraint keeps only top-1 (counted wrong), ng lets all through (hit)."""
    boxes = [[0, 0, 50, 50], [100, 100, 40, 40]]
    gt = _mini_graph(["person", "chair"], [(0, "sitting on", 1)], boxes)
    pred = _mini_graph(["person", "chair"], [(0, "sitting on", 1)], boxes)
    # Insert an additional higher-scoring wrong predicate for the same pair
    pred["edges"].insert(0, {"id": "e9", "subject": "n0", "predicate": "next to",
                             "object": "n1", "confidence": 0.99})
    r = evaluate(pred, gt, protocols=["phrase"], match="closed", other_metrics=[])
    entry = r["protocols"]["phrase"]
    assert entry["recall"]["all"] == 0.0      # constraint: pair keeps only "next to"
    assert entry["ng_recall"]["all"] == 1.0   # no constraint: the second edge also counts
    assert entry["topk_accuracy"]["all"] == 1.0


def test_closed_vocab_strictness_and_oov():
    gt = _mini_graph(["pigeon"], [])
    pred = _mini_graph(["pigeons"], [])  # singular/plural does not match under closed
    r = evaluate(pred, gt, protocols=["phrase"], match="closed",
                 other_metrics=["nodes"],
                 vocab={"labels": ["pigeon", "person"], "predicates": ["on"]})
    assert r["other"]["node_recall"] == 0.0
    assert r["other"]["oov_label_rate"] == 1.0  # "pigeons" not in the vocabulary
    # exact mode is lenient about singular/plural
    r2 = evaluate(pred, gt, protocols=["phrase"], match="exact",
                  other_metrics=["nodes"])
    assert r2["other"]["node_recall"] == 1.0


def test_evaluate_sample_count_mismatch():
    import json
    gold = json.load(open("examples/eval/gold.json"))
    with pytest.raises(ValueError):
        evaluate([gold, gold], gold)

def test_video_track_grounding_iou_and_protocols():
    """video_track grounding: st-IoU participates in node correspondence and grounding metrics."""
    from omnisg.eval import evaluate

    def graph(jitter, pred_name):
        return {
            "meta": {"modality": "video"},
            "nodes": [
                {"id": "n0", "label": "girl",
                 "grounding": {"type": "video_track", "time_range": [0.0, 8.0],
                               "track": [{"frame": f, "time": float(f),
                                          "bbox": [100 + jitter, 80, 60, 160]}
                                         for f in (0, 2, 4, 6)]}},
                {"id": "n1", "label": "ball",
                 "grounding": {"type": "video_track", "time_range": [2.0, 8.0],
                               "track": [{"frame": f, "time": float(f),
                                          "bbox": [150 + jitter, 140, 30, 30]}
                                         for f in (2, 4, 6)]}},
            ],
            "edges": [{"id": "e0", "subject": "n0", "predicate": pred_name,
                       "object": "n1", "time_range": [2.0, 6.0]}],
        }

    report = evaluate(graph(5, "holding"), graph(0, "holding"), match="exact")
    # Slight box jitter: st-IoU high but < 1, all nodes correspond
    assert report["other"]["grounding_evaluated"] == 2
    assert 0.5 < report["other"]["grounding_mean_iou"] < 1.0
    assert report["protocols"]["sgdet"]["recall"]["all"] == 1.0
    assert report["protocols"]["predcls"]["recall"]["all"] == 1.0

    # Fully displaced track (large translation) -> localization protocols must not hit
    report_bad = evaluate(graph(500, "holding"), graph(0, "holding"), match="exact")
    assert report_bad["protocols"]["sgdet"]["recall"]["all"] == 0.0
    assert report_bad["protocols"]["phrase"]["recall"]["all"] == 1.0  # label-level still hits


def test_hungarian_correspondence_beats_greedy():
    """When one predicted box covers two GT boxes, greedy grabbing the high-IoU slot
    squeezes out the other prediction (only 1 pair left); Hungarian optimal assignment
    should produce 2 pairs."""
    from omnisg.core.schema import SceneGraph
    from omnisg.eval.matcher import LabelMatcher
    from omnisg.eval.metrics import correspond_nodes

    def g(nodes):
        return SceneGraph.model_validate({
            "meta": {"modality": "image"},
            "nodes": [{"id": nid, "label": "person",
                       "grounding": {"type": "image_region", "bbox": box}}
                      for nid, box in nodes],
            "edges": []})

    gt = g([("g1", [0, 0, 100, 100]), ("g2", [70, 0, 100, 100])])
    # A: IoU 0.667 with g1, 0.333 with g2 (covers both); B: IoU 0.566 with g1 only
    pred = g([("A", [20, 0, 100, 100]), ("B", [15, 15, 100, 100])])
    corr = correspond_nodes(pred, gt, LabelMatcher("exact"), "sgcls",
                            iou_threshold=0.3)
    # Greedy would yield {A: g1} (B unmatched); Hungarian should match both pairs
    assert corr == {"A": "g2", "B": "g1"}


def test_obb3d_iou():
    from omnisg.core.schema import Box3D
    from omnisg.eval.metrics import _obb3d_iou

    a = Box3D(center=[0, 0, 0.5], size=[2, 1, 1], rotation=[0.0])
    assert _obb3d_iou(a, a) == pytest.approx(1.0)
    # Half translation: x overlap 1/2 -> IoU = 1/3
    b = Box3D(center=[1, 0, 0.5], size=[2, 1, 1], rotation=[0.0])
    assert _obb3d_iou(a, b) == pytest.approx(1 / 3, abs=1e-6)
    # 90-degree rotation (symmetric box with length/width swapped): intersection is 1x1 -> IoU = 1/3
    import math
    c = Box3D(center=[0, 0, 0.5], size=[2, 1, 1], rotation=[math.pi / 2])
    assert _obb3d_iou(a, c) == pytest.approx(1 / 3, abs=1e-4)
    # No overlap in z -> 0
    d = Box3D(center=[0, 0, 5.0], size=[2, 1, 1], rotation=[0.0])
    assert _obb3d_iou(a, d) == 0.0


import os as _os
import pytest as _pytest


@_pytest.mark.skipif(
    not _os.path.isdir("examples/3D"), reason="3RScan example data not present")
def test_dssg_converter_and_upper_bound():
    """3DSSG GT conversion + GT segmentation upper-bound mode: nonzero recall expected under PredCls."""
    from pathlib import Path

    from omnisg import parse
    from omnisg.eval import evaluate
    from omnisg.eval.converters import dssg_to_graph

    scan = next(p for p in sorted(Path("examples/3D").iterdir())
                if p.is_dir() and (p / "labels.instances.annotated.v2.ply").exists())
    gt = dssg_to_graph(str(scan))
    assert len(gt.nodes) > 5 and len(gt.edges) > 5
    assert all(n.grounding and n.grounding.type == "pc_segment" for n in gt.nodes)

    pred = parse(str(scan / "labels.instances.annotated.v2.ply"), model="mock",
                 config={"pointcloud": {"seg": "gt", "label_source": "hint",
                                       "semantic_relations": False}})
    report = evaluate(pred, gt, protocols=["predcls", "phrase"], match="synset")
    # GT segmentation + GT label naming: most node correspondences should hold, predicate rules hit nonzero
    assert report["other"]["node_f1"] > 0.8
    assert report["protocols"]["predcls"]["recall"]["all"] > 0.05
