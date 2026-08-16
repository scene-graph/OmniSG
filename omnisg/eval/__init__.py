"""OmniSG evaluation entry point: evaluate(pred, gt) — one implementation shared by Web / CLI / SDK.

The report is hierarchical (mirroring how Scene-Graph-Benchmark organizes things):
  1. Task settings (protocols): phrase / sgdet / sgcls / predcls, multiple can be evaluated at once;
  2. Triplet metrics under each protocol: R@K (graph constraint) / ng-R@K / mR@K / A@K;
  3. Other metrics (other): predicate accuracy, node P/R/F1, grounding IoU, OOV rate.
Matching criteria (match mode, IoU threshold) are independent of this hierarchy and apply to all metrics.

Input forms (for pred and gt alike): a single SceneGraph JSON file path / dict /
SceneGraph object, or a multi-sample JSON array (aligned by index on both sides; lengths must match).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Optional, Union

from ..core.schema import SceneGraph
from .matcher import LabelMatcher, _normalize
from .metrics import (DEFAULT_KS, IOU_MODES, correspond_nodes,
                      grounding_metrics, node_metrics, predicate_metrics,
                      triplet_scores)

ALL_PROTOCOLS = ["phrase", "sgdet", "sgcls", "predcls"]
ALL_TRIPLET_METRICS = ["recall", "ng_recall", "mean_recall", "topk_accuracy"]
ALL_OTHER_METRICS = ["predicate", "nodes", "grounding"]

GraphsInput = Union[str, dict, list, SceneGraph]


def _load_graphs(source: GraphsInput) -> list[SceneGraph]:
    if isinstance(source, SceneGraph):
        return [source]
    if isinstance(source, (str, Path)):
        source = json.loads(Path(source).read_text(encoding="utf-8"))
    if isinstance(source, dict):
        return [SceneGraph.model_validate(source)]
    if isinstance(source, list):
        return [SceneGraph.model_validate(item) for item in source]
    raise TypeError(f"unsupported graphs input: {type(source)}")


def evaluate(pred: GraphsInput, gt: GraphsInput, *,
             protocols: Union[str, list[str]] = "all",
             triplet_metrics: Union[str, list[str]] = "all",
             other_metrics: Union[str, list[str]] = "all",
             match: str = "synset",
             vocab: Optional[Union[str, dict]] = None,
             soft_threshold: float = 0.9,
             ks: list[int] = DEFAULT_KS,
             iou_threshold: float = 0.5) -> dict:
    protocols = ALL_PROTOCOLS if protocols in ("all", None) else list(protocols)
    triplet_metrics = (ALL_TRIPLET_METRICS if triplet_metrics in ("all", None)
                       else list(triplet_metrics))
    other_metrics = (ALL_OTHER_METRICS if other_metrics in ("all", None)
                     else list(other_metrics))
    for proto in protocols:
        if proto not in ALL_PROTOCOLS:
            raise ValueError(f"unknown protocol {proto!r} (available: {ALL_PROTOCOLS})")

    preds = _load_graphs(pred)
    gts = _load_graphs(gt)
    if len(preds) != len(gts):
        raise ValueError(f"pred/gt sample count mismatch: {len(preds)} vs {len(gts)}")
    matcher = LabelMatcher(match, soft_threshold=soft_threshold)
    if isinstance(vocab, str):
        vocab = json.loads(Path(vocab).read_text(encoding="utf-8"))

    k_labels = [str(k) for k in sorted(set(ks))] + ["all"]

    # ---- per-sample accumulation (micro; mR@K is macro-averaged after per-predicate accumulation) ----
    acc = {proto: {"gt": 0,
                   "recall": defaultdict(int), "ng_recall": defaultdict(int),
                   "topk_accuracy": defaultdict(int),
                   "per_pred": {kl: defaultdict(lambda: [0, 0]) for kl in k_labels}}
           for proto in protocols}
    pair_total = pred_correct = 0
    confusion: dict = defaultdict(lambda: defaultdict(int))
    n_pred_nodes = n_gt_nodes = n_matched = 0
    g_evaluated = g_iou_sum = g_hits = 0
    oov_labels = oov_predicates = n_labels = n_predicates = 0

    for p, g in zip(preds, gts):
        corr_cache: dict = {}
        for proto in protocols:
            corr = None
            if proto in IOU_MODES:
                cache_key = "sgdet" if proto == "sgdet" else "loc"
                if cache_key not in corr_cache:
                    corr_cache[cache_key] = correspond_nodes(
                        p, g, matcher, proto, iou_threshold)
                corr = corr_cache[cache_key]
            scores = triplet_scores(p, g, matcher, proto, corr, ks)
            a = acc[proto]
            a["gt"] += scores["gt_total"]
            for kl in k_labels:
                a["recall"][kl] += scores["recall"][kl]
                a["ng_recall"][kl] += scores["ng_recall"][kl]
                a["topk_accuracy"][kl] += scores["topk_accuracy"][kl]
                for name, (hit, total) in scores["per_predicate"][kl].items():
                    a["per_pred"][kl][name][0] += hit
                    a["per_pred"][kl][name][1] += total
        if "predicate" in other_metrics:
            pm = predicate_metrics(p, g, matcher)
            pair_total += pm["pairs_matched"]
            pred_correct += pm["predicate_correct"]
            for gt_p, row in pm["confusion"].items():
                for pd_p, cnt in row.items():
                    confusion[gt_p][pd_p] += cnt
        if "nodes" in other_metrics:
            nm = node_metrics(p, g, matcher)
            n_pred_nodes += nm["n_pred"]
            n_gt_nodes += nm["n_gt"]
            n_matched += nm["matched"]
        if "grounding" in other_metrics:
            gm = grounding_metrics(p, g, matcher, iou_threshold)
            g_evaluated += gm["evaluated"]
            g_iou_sum += gm["iou_sum"]
            g_hits += gm["hit_at_thr"]
        if vocab:
            label_set = {_normalize(v) for v in vocab.get("labels", [])}
            pset = {_normalize(v) for v in vocab.get("predicates", [])}
            for node in p.nodes:
                n_labels += 1
                oov_labels += bool(label_set) and _normalize(node.label) not in label_set
            for edge in p.edges:
                n_predicates += 1
                oov_predicates += bool(pset) and _normalize(edge.predicate) not in pset

    # ---- aggregation ----
    def _safe(a, b):
        return round(a / b, 4) if b else None

    report: dict = {
        "config": {
            "samples": len(preds),
            "protocols": protocols,
            "match_mode": matcher.mode,
            "match_requested": matcher.requested_mode,
            "closed_vocab": bool(vocab),
            "ks": sorted(set(ks)),
            "iou_threshold": iou_threshold,
            "notes": matcher.notes,
        },
        "protocols": {},
        "other": {},
        "confusion": {},  # for export/deep-dives only; the Web UI hides it by default
    }
    for proto in protocols:
        a = acc[proto]
        entry: dict = {}
        if "recall" in triplet_metrics:
            entry["recall"] = {kl: _safe(a["recall"][kl], a["gt"]) for kl in k_labels}
        if "ng_recall" in triplet_metrics:
            entry["ng_recall"] = {kl: _safe(a["ng_recall"][kl], a["gt"]) for kl in k_labels}
        if "mean_recall" in triplet_metrics:
            entry["mean_recall"] = {}
            for kl in k_labels:
                recalls = [hit / total for hit, total in a["per_pred"][kl].values() if total]
                entry["mean_recall"][kl] = (round(sum(recalls) / len(recalls), 4)
                                            if recalls else None)
        if "topk_accuracy" in triplet_metrics:
            entry["topk_accuracy"] = {kl: _safe(a["topk_accuracy"][kl], a["gt"])
                                      for kl in k_labels}
        report["protocols"][proto] = entry

    other = report["other"]
    other["gt_triplets"] = acc[protocols[0]]["gt"] if protocols else None
    if "predicate" in other_metrics:
        other["predicate_accuracy"] = _safe(pred_correct, pair_total)
        other["predicate_pairs"] = pair_total
        report["confusion"] = {k: dict(v) for k, v in confusion.items()}
    if "nodes" in other_metrics:
        other["node_precision"] = _safe(n_matched, n_pred_nodes)
        other["node_recall"] = _safe(n_matched, n_gt_nodes)
        pr, rc = other["node_precision"], other["node_recall"]
        other["node_f1"] = round(2 * pr * rc / (pr + rc), 4) if pr and rc else None
    if "grounding" in other_metrics:
        other["grounding_mean_iou"] = _safe(g_iou_sum, g_evaluated)
        other[f"grounding_acc@{iou_threshold}"] = _safe(g_hits, g_evaluated)
        other["grounding_evaluated"] = g_evaluated
    if vocab:
        other["oov_label_rate"] = _safe(oov_labels, n_labels)
        other["oov_predicate_rate"] = _safe(oov_predicates, n_predicates)
    return report


_METRIC_NAMES = {"recall": "Recall@K",
                 "ng_recall": "No Graph Constraint Recall@K",
                 "mean_recall": "Mean Recall@K",
                 "topk_accuracy": "Top@K Accuracy"}


def report_to_markdown(report: dict) -> str:
    cfg = report["config"]
    lines = ["# OmniSG Evaluation Report", "",
             f"- samples: {cfg['samples']} · match: {cfg['match_mode']}"
             f" · IoU threshold: {cfg['iou_threshold']}"
             + (" · closed-vocab ✓" if cfg.get("closed_vocab") else "")]
    for note in cfg.get("notes", []):
        lines.append(f"- ⚠ {note}")
    k_labels = [str(k) for k in cfg["ks"]] + ["all"]
    for proto, entry in report.get("protocols", {}).items():
        lines += ["", f"## {proto}", "",
                  "| Metric | " + " | ".join(f"@{kl}" for kl in k_labels) + " |",
                  "|" + "---|" * (len(k_labels) + 1)]
        for key, values in entry.items():
            row = [str(values.get(kl, "–")) for kl in k_labels]
            lines.append(f"| {_METRIC_NAMES.get(key, key)} | " + " | ".join(row) + " |")
    if report.get("other"):
        lines += ["", "## Other Metrics", "", "| Metric | Value |", "|---|---|"]
        for key, value in report["other"].items():
            lines.append(f"| {key} | {value} |")
    return "\n".join(lines)


def report_to_csv(report: dict) -> str:
    rows = ["metric,value"]
    for proto, entry in report.get("protocols", {}).items():
        for key, values in entry.items():
            for kl, v in values.items():
                rows.append(f"{proto}/{key}@{kl},{v}")
    rows += [f"other/{k},{v}" for k, v in report.get("other", {}).items()]
    return "\n".join(rows)
