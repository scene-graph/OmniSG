"""Video pipeline, steps 4-5: 关系时序聚合 + track 反推时间区间。

temporal_aggregate（OmniSG-Design.md §4.3）：
  把逐帧关系观测按 (subject, object) pair 聚合成带 time_range 的时序边——
  ① 缺口容忍：谓词在中间关键帧缺失（VLM 漏检）但前后都在 → 桥接
     （gap ≤ video.gap_tolerance 个关键帧，默认 1），span 不碎裂；
  ② 变化仲裁：相邻关键帧同一 pair 谓词不同（holding→carrying）且不在
     同义表内时，拿两帧图像问一次 VLM"关系是否真的变了"；答"没变"则
     统一为规范谓词合并 span，答"变了"则分裂为两条边（时序信号本体）；
     裁定按 (谓词A, 谓词B) 全局缓存，成本 ≈ 变化边界种类数；
  ③ 边置信度 = 区间内被观测到的关键帧占比（support ratio）。

span_recalibrate：
  用 track_associate 的稠密 track 反推最终时间区间并组装 SceneGraph——
  node 的可见区间 = track 中 mask/bbox 非空的时间范围（物体离场自动截断）；
  edge 的 time_range 与两端 node 可见区间取交集（消除"物体已出画但关系
  还在"的矛盾）。纯几何后处理，无模型成本。
"""
from __future__ import annotations

from typing import Optional

from ..core.context import PipelineContext
from ..core.registry import register
from ..core.schema import (Edge, Meta, Node, SceneGraph, VideoFrameRegion,
                           VideoTrackGrounding)
from ..llm import LLMClient, resolve_model

ARBITRATE_SYSTEM = """\
You judge relation continuity in a video. You get two consecutive keyframes and
two predicates describing the relation between the SAME subject and object in
each frame. Decide whether the relation actually changed, or whether both
predicates describe one continuous, unchanged relation phrased differently
(e.g. "holding" vs "carrying" while the person keeps gripping the object).

Return ONLY a JSON object:
{"same": true, "predicate": "one canonical predicate for the continuous relation"}
or
{"same": false}"""

ARBITRATE_USER = """Did the relation actually change between these two frames? Respond with JSON only.

Subject: {subject}
Object: {object}
Earlier predicate: "{p1}" (first image, t={t1}s)
Later predicate: "{p2}" (second image, t={t2}s)"""


@register("temporal_aggregate")
def temporal_aggregate(ctx: PipelineContext) -> PipelineContext:
    frame_graphs = ctx.state.get("frame_graphs")
    assign = ctx.state.get("entity_assign")
    if frame_graphs is None or assign is None:
        raise ValueError("temporal_aggregate requires frame_graphs + entity_assign "
                         "(run per_frame_sg and track_associate first)")
    keyframes = ctx.state.get("keyframes") or []
    info = ctx.state.get("video_info") or {}
    duration = info.get("duration", keyframes[-1]["time"] if keyframes else 0.0)
    gap_tol = int((ctx.config.get("video") or {}).get("gap_tolerance", 1))

    names = {nd["uid"]: nd["name"] for nd in ctx.state.get("tracks", [])}
    entry = resolve_model(ctx.model, ctx.config.get("registry"))
    client = LLMClient(entry)

    # ① pair × 关键帧 → 谓词观测集合
    n_frames = len(frame_graphs)
    obs: dict[tuple[int, int], dict[int, set[str]]] = {}
    n_obs = 0
    for fi, fg in enumerate(frame_graphs):
        for rel in fg["relations"]:
            s = assign.get((fi, rel["subject"]))
            o = assign.get((fi, rel["object"]))
            if s is None or o is None or s == o:
                continue
            obs.setdefault((s, o), {}).setdefault(fi, set()).add(rel["predicate"])
            n_obs += 1

    # ② 变化仲裁（全局 (p1,p2) 缓存）；答"没变"记入重命名表
    verdict_cache: dict[frozenset, Optional[str]] = {}  # {p1,p2} → 规范谓词 | None(真变化)
    arbitrated = 0

    def arbitrate(pair: tuple[int, int], fi: int, p1: str, p2: str) -> Optional[str]:
        nonlocal arbitrated
        key = frozenset({p1, p2})
        if key in verdict_cache:
            return verdict_cache[key]
        kf1, kf2 = frame_graphs[fi]["kf"], frame_graphs[fi + 1]["kf"]
        try:
            result = client.chat_json(
                ARBITRATE_SYSTEM,
                ARBITRATE_USER.format(subject=names.get(pair[0], "subject"),
                                      object=names.get(pair[1], "object"),
                                      p1=p1, t1=kf1["time"], p2=p2, t2=kf2["time"]),
                images=[kf1["path"], kf2["path"]])
        except Exception:
            result = {"same": False}
        arbitrated += 1
        canonical = ((result.get("predicate") or p1).strip().lower()
                     if result.get("same") else None)
        verdict_cache[key] = canonical
        return canonical

    for pair, by_frame in obs.items():
        for fi in sorted(by_frame):
            if fi + 1 not in by_frame:
                continue
            cur, nxt = by_frame[fi], by_frame[fi + 1]
            for p1 in sorted(cur - nxt):
                for p2 in sorted(nxt - cur):
                    canonical = arbitrate(pair, fi, p1, p2)
                    if canonical:  # 同一持续关系 → 全时段统一为规范谓词
                        for preds in by_frame.values():
                            if p1 in preds or p2 in preds:
                                preds.discard(p1)
                                preds.discard(p2)
                                preds.add(canonical)

    # ③ 逐谓词分段 + 缺口桥接 → 时序边
    edges = []
    bridged = 0
    for (s, o), by_frame in obs.items():
        preds = {p for ps in by_frame.values() for p in ps}
        for p in sorted(preds):
            frames = sorted(fi for fi, ps in by_frame.items() if p in ps)
            segments: list[list[int]] = []
            for fi in frames:
                if segments and fi - segments[-1][-1] <= gap_tol + 1:
                    if fi - segments[-1][-1] > 1:
                        bridged += 1
                    segments[-1].append(fi)
                else:
                    segments.append([fi])
            for seg in segments:
                f0, f1 = seg[0], seg[-1]
                t0 = keyframes[f0]["time"]
                t1 = duration if f1 >= n_frames - 1 else keyframes[f1 + 1]["time"]
                support = len(seg) / (f1 - f0 + 1)
                edges.append({"subject": s, "object": o, "predicate": p,
                              "time_range": [round(t0, 2), round(t1, 2)],
                              "confidence": round(support, 2)})
    edges.sort(key=lambda e: (e["time_range"][0], e["predicate"]))
    ctx.state["temporal_edges"] = edges

    parts = [f"temporal aggregation: {n_obs} per-frame observations → {len(edges)} temporal edges"]
    detail = []
    if arbitrated:
        same_n = sum(1 for v in verdict_cache.values() if v)
        detail.append(f"change arbitration {arbitrated} calls ({same_n} unified predicates)")
    if bridged:
        detail.append(f"gap bridging {bridged}")
    if detail:
        parts.append(" (" + ", ".join(detail) + ")")
    ctx.state["_last_summary"] = "".join(parts)
    ctx.state["_last_output"] = {"edges": edges}
    return ctx


@register("span_recalibrate")
def span_recalibrate(ctx: PipelineContext) -> PipelineContext:
    tracks = ctx.state.get("tracks")
    temporal_edges = ctx.state.get("temporal_edges")
    if tracks is None or temporal_edges is None:
        raise ValueError("span_recalibrate requires tracks + temporal_edges")
    info = ctx.state.get("video_info") or {}
    duration = float(info.get("duration") or 0.0)

    # ① node 可见区间 = track 覆盖范围（尾端补一个采样步长，钳到片尾）
    nodes: list[Node] = []
    uid_to_id: dict[int, str] = {}
    span_of: dict[str, list[float]] = {}
    for i, nd in enumerate(tracks):
        node_id = f"n{i}"
        uid_to_id[nd["uid"]] = node_id
        grounding = None
        if nd["track"]:
            times = [r["time"] for r in nd["track"]]
            step = (min(t2 - t1 for t1, t2 in zip(times, times[1:]))
                    if len(times) > 1 else 0.5)
            t0 = times[0]
            t1 = min(duration or times[-1] + step, times[-1] + step)
            span_of[node_id] = [round(t0, 2), round(t1, 2)]
            grounding = VideoTrackGrounding(
                time_range=span_of[node_id],
                track=[VideoFrameRegion(frame=r["frame"], time=r["time"],
                                        bbox=r["bbox"], mask_rle=r["mask_rle"])
                       for r in nd["track"]])
        nodes.append(Node(id=node_id,
                          label=nd["labels"].most_common(1)[0][0],
                          attributes=nd["attributes"],
                          grounding=grounding))

    # ② edge 区间与两端 node 可见区间取交集
    edges: list[Edge] = []
    clamped = 0
    for rel in temporal_edges:
        subj = uid_to_id.get(rel["subject"])
        obj = uid_to_id.get(rel["object"])
        if not subj or not obj:
            continue
        tr = list(rel["time_range"])
        for nid in (subj, obj):
            span = span_of.get(nid)
            if span:
                new_tr = [max(tr[0], span[0]), min(tr[1], span[1])]
                if new_tr[0] < new_tr[1]:
                    if new_tr != tr:
                        clamped += 1
                    tr = new_tr
        edges.append(Edge(id=f"e{len(edges)}", subject=subj,
                          predicate=rel["predicate"], object=obj,
                          confidence=float(rel.get("confidence", 1.0)),
                          time_range=[round(tr[0], 2), round(tr[1], 2)]))

    ctx.graph = SceneGraph(
        meta=Meta(modality="video", source_file=ctx.source_file,
                  pipeline=[s.op for s in ctx.steps], model=ctx.model),
        nodes=nodes, edges=edges)
    tracked = sum(1 for n in nodes if n.grounding)
    summary = f"span recalibration: {tracked}/{len(nodes)} objects have tracks"
    if clamped:
        summary += f", {clamped} edge ranges tightened to visibility"
    ctx.state["_last_summary"] = summary
    ctx.state["_last_output"] = None
    return ctx
