"""M3 评测模块测试：匹配器 / 指标 / evaluate 端到端。"""
import pytest

from omnisg.eval import evaluate
from omnisg.eval.matcher import LabelMatcher
from omnisg.eval.metrics import _box_iou, _span_iou


def test_matcher_exact_mode():
    m = LabelMatcher("exact")
    assert m.match("Person", "person")
    assert m.match("pigeons", "pigeon")  # 朴素单复数
    assert not m.match("man", "person")  # exact 下不跨词


def test_matcher_synset_mode():
    m = LabelMatcher("synset")
    if m.mode != "synset":
        pytest.skip("WordNet 不可用，synset 已降级")
    assert m.match("man", "person")      # 2 跳上位词
    assert m.match("car", "automobile")  # 同义集
    assert not m.match("cat", "dog")     # 兄弟词不误配


def test_box_iou():
    assert _box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert _box_iou([0, 0, 10, 10], [20, 20, 5, 5]) == 0.0
    assert abs(_box_iou([0, 0, 10, 10], [5, 0, 10, 10]) - 1 / 3) < 1e-6


def test_span_iou():
    assert _span_iou([{"start": 0, "end": 10}], [{"start": 0, "end": 10}]) == 1.0
    assert _span_iou([{"start": 0, "end": 10}], [{"start": 5, "end": 15}]) == pytest.approx(1 / 3)


def test_evaluate_on_examples():
    """examples/eval/{gold,pred}.json 的文本样本：设计好的半对半错样例。
    （示例文件现为 [text, video] 数组，此测试只取文本样本）"""
    import json

    gold_text = json.load(open("examples/eval/gold.json"))[0]
    pred_text = json.load(open("examples/eval/pred.json"))[0]
    report = evaluate(pred_text, gold_text, protocols=["phrase"], match="synset")
    phrase = report["protocols"]["phrase"]
    other = report["other"]
    # GT 3 条关系：feeding 命中（woman~girl, pigeons~pigeon）；
    # next to vs standing near 谓词不同：pair 配上但谓词错；
    # dog waiting beside 完全丢失（pred 无 dog）→ Recall@all = 1/3
    assert other["gt_triplets"] == 3
    assert phrase["recall"]["all"] == pytest.approx(1 / 3, abs=1e-4)
    assert phrase["ng_recall"]["all"] == pytest.approx(1 / 3, abs=1e-4)
    # A@K：给定 pair 时也只有 feeding 谓词正确 → 1/3
    assert phrase["topk_accuracy"]["all"] == pytest.approx(1 / 3, abs=1e-4)
    # subject/object 配对成功 2 对（feeding 与 next to），谓词对 1 → acc 0.5
    assert other["predicate_pairs"] == 2
    assert other["predicate_accuracy"] == pytest.approx(0.5, abs=1e-4)
    # 节点：pred 4 个中 3 个可与 GT 配对（woman/pigeons/fountain），GT 4 个
    assert other["node_precision"] == pytest.approx(3 / 4, abs=1e-4)
    assert other["node_recall"] == pytest.approx(3 / 4, abs=1e-4)
    # grounding：3 对中 2 对 span 完全一致，1 对（fountain）部分重叠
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
    """快速构图：labels=[l0,l1..], edges=[(si,pred,oi)], boxes 与 labels 对齐。"""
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
    """同框、类别错、谓词对：PredCls 满分，SGCls 记错。"""
    boxes = [[0, 0, 50, 50], [100, 100, 40, 40]]
    gt = _mini_graph(["person", "chair"], [(0, "sitting on", 1)], boxes)
    pred = _mini_graph(["dog", "table"], [(0, "sitting on", 1)], boxes)  # 类别全错
    r = evaluate(pred, gt, protocols=["predcls", "sgcls"], match="closed",
                 other_metrics=[])
    assert r["protocols"]["predcls"]["recall"]["all"] == 1.0  # 只判谓词
    assert r["protocols"]["sgcls"]["recall"]["all"] == 0.0    # 类别也要对


def test_protocol_sgdet_iou_constraint():
    """label 全对但框漂移超过 IoU 0.5：phrase 命中、SGDet 不命中。"""
    gt = _mini_graph(["person", "chair"], [(0, "sitting on", 1)],
                     [[0, 0, 50, 50], [100, 100, 40, 40]])
    pred = _mini_graph(["person", "chair"], [(0, "sitting on", 1)],
                       [[200, 200, 50, 50], [300, 300, 40, 40]])  # 框完全漂移
    r = evaluate(pred, gt, protocols=["phrase", "sgdet"], match="closed",
                 other_metrics=[])
    assert r["protocols"]["phrase"]["recall"]["all"] == 1.0
    assert r["protocols"]["sgdet"]["recall"]["all"] == 0.0


def test_graph_constraint_vs_ng():
    """同一 pair 双谓词预测：graph constraint 只留 top-1（记错），ng 全放行（命中）。"""
    boxes = [[0, 0, 50, 50], [100, 100, 40, 40]]
    gt = _mini_graph(["person", "chair"], [(0, "sitting on", 1)], boxes)
    pred = _mini_graph(["person", "chair"], [(0, "sitting on", 1)], boxes)
    # 同 pair 再插入一条更高分的错误谓词
    pred["edges"].insert(0, {"id": "e9", "subject": "n0", "predicate": "next to",
                             "object": "n1", "confidence": 0.99})
    r = evaluate(pred, gt, protocols=["phrase"], match="closed", other_metrics=[])
    entry = r["protocols"]["phrase"]
    assert entry["recall"]["all"] == 0.0      # constraint：pair 只留 "next to"
    assert entry["ng_recall"]["all"] == 1.0   # 无约束：第二条也参与
    assert entry["topk_accuracy"]["all"] == 1.0


def test_closed_vocab_strictness_and_oov():
    gt = _mini_graph(["pigeon"], [])
    pred = _mini_graph(["pigeons"], [])  # closed 下单复数不匹配
    r = evaluate(pred, gt, protocols=["phrase"], match="closed",
                 other_metrics=["nodes"],
                 vocab={"labels": ["pigeon", "person"], "predicates": ["on"]})
    assert r["other"]["node_recall"] == 0.0
    assert r["other"]["oov_label_rate"] == 1.0  # "pigeons" 不在词表
    # exact 模式则宽容单复数
    r2 = evaluate(pred, gt, protocols=["phrase"], match="exact",
                  other_metrics=["nodes"])
    assert r2["other"]["node_recall"] == 1.0


def test_evaluate_sample_count_mismatch():
    import json
    gold = json.load(open("examples/eval/gold.json"))
    with pytest.raises(ValueError):
        evaluate([gold, gold], gold)

def test_video_track_grounding_iou_and_protocols():
    """video_track grounding: st-IoU 参与节点对应与 grounding 指标。"""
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
    # 轻微框抖动：st-IoU 高但 < 1，节点全部对应上
    assert report["other"]["grounding_evaluated"] == 2
    assert 0.5 < report["other"]["grounding_mean_iou"] < 1.0
    assert report["protocols"]["sgdet"]["recall"]["all"] == 1.0
    assert report["protocols"]["predcls"]["recall"]["all"] == 1.0

    # 完全错开的 track（大幅平移）→ 定位协议不应命中
    report_bad = evaluate(graph(500, "holding"), graph(0, "holding"), match="exact")
    assert report_bad["protocols"]["sgdet"]["recall"]["all"] == 0.0
    assert report_bad["protocols"]["phrase"]["recall"]["all"] == 1.0  # 标签级仍命中


def test_hungarian_correspondence_beats_greedy():
    """一个预测框同时压住两个 GT 时，贪心把高 IoU 坑位抢走会挤掉另一个
    预测（只剩 1 对）；匈牙利最优指派应配出 2 对。"""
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
    # A 与 g1 IoU 0.667、与 g2 0.333（双压）；B 只与 g1 IoU 0.566
    pred = g([("A", [20, 0, 100, 100]), ("B", [15, 15, 100, 100])])
    corr = correspond_nodes(pred, gt, LabelMatcher("exact"), "sgcls",
                            iou_threshold=0.3)
    # 贪心会得到 {A: g1}（B 落空）；匈牙利应两对全配上
    assert corr == {"A": "g2", "B": "g1"}


def test_obb3d_iou():
    from omnisg.core.schema import Box3D
    from omnisg.eval.metrics import _obb3d_iou

    a = Box3D(center=[0, 0, 0.5], size=[2, 1, 1], rotation=[0.0])
    assert _obb3d_iou(a, a) == pytest.approx(1.0)
    # 平移一半：x 重叠 1/2 → IoU = 1/3
    b = Box3D(center=[1, 0, 0.5], size=[2, 1, 1], rotation=[0.0])
    assert _obb3d_iou(a, b) == pytest.approx(1 / 3, abs=1e-6)
    # 旋转 90°（长宽互换的对称盒）：交为 1×1 → IoU = 1/3
    import math
    c = Box3D(center=[0, 0, 0.5], size=[2, 1, 1], rotation=[math.pi / 2])
    assert _obb3d_iou(a, c) == pytest.approx(1 / 3, abs=1e-4)
    # z 不相交 → 0
    d = Box3D(center=[0, 0, 5.0], size=[2, 1, 1], rotation=[0.0])
    assert _obb3d_iou(a, d) == 0.0


import os as _os
import pytest as _pytest


@_pytest.mark.skipif(
    not _os.path.isdir("examples/3D"), reason="3RScan example data not present")
def test_dssg_converter_and_upper_bound():
    """3DSSG GT 转换 + GT 分割上限模式：PredCls 下应有非零 recall。"""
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
    # GT 分割 + GT 标签命名：节点对应应大部分成立，谓词规则命中非零
    assert report["other"]["node_f1"] > 0.8
    assert report["protocols"]["predcls"]["recall"]["all"] > 0.05
