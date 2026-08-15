"""Video pipeline, step 3: 跨帧身份关联 + SAM2 稠密传播 track。

"检测 ↔ 传播"交替（OmniSG-Design.md §4.3）：
  ① 关键帧 k 的实体检测（per_frame_sg 粗框）与 SAM2 从 k-1 传播过来的
     mask 做 IoU 贪心匹配 —— 传播 mask 本身就是最强的跨帧身份证据，
     不依赖文本 label 匹配（两只狗也不会串）；
  ② 未匹配的检测 = 新物体入场：先做一次逐实体精确定位（_locate_one，
     物体表面代表点），再以点提示注册进 SAM2 视频 session；
  ③ 传播 mask 丢失（遮挡/漂移）而检测按名字对上的对象：用该帧检测
     重新锚定（re-anchor），track 得以延续；
  ④ 最后一个关键帧之后继续传播到片尾，track 覆盖全片。

SAM2 权重未就绪时降级为稀疏关联：跨关键帧按"稳定实体名 → label+粗框
IoU"贪心匹配，track 仅含关键帧粗框（无 mask）。
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from ..core.context import PipelineContext
from ..core.registry import register
from ..llm import LLMClient, resolve_model
from .image_ground import _iou, _locate_one

# 传播 mask 与检测粗框的 IoU 匹配阈值；带名字佐证时放宽
_IOU_MATCH = 0.2
_IOU_MATCH_NAMED = 0.05


def _mask_bbox(mask) -> Optional[list[float]]:
    import numpy as np

    ys, xs = np.where(mask)
    if not len(xs):
        return None
    return [round(float(xs.min()), 1), round(float(ys.min()), 1),
            round(float(xs.max() - xs.min()), 1), round(float(ys.max() - ys.min()), 1)]


def _new_node(uid: int, det: dict, next_uid: list[int]) -> dict:
    next_uid[0] = uid + 1
    return {"uid": uid, "name": det["name"], "labels": Counter([det["label"]]),
            "attributes": list(det.get("attributes") or []), "track": []}


def _merge_det(node: dict, det: dict) -> None:
    node["labels"][det["label"]] += 1
    for a in det.get("attributes") or []:
        if a not in node["attributes"]:
            node["attributes"].append(a)


@register("track_associate")
def track_associate(ctx: PipelineContext) -> PipelineContext:
    frame_graphs = ctx.state.get("frame_graphs")
    info = ctx.state.get("video_info") or {}
    if not frame_graphs:
        raise ValueError("track_associate requires frame_graphs (run per_frame_sg first)")

    video_cfg = ctx.config.get("video") or {}
    sam2_cfg = ctx.config.get("sam2") or {}
    entry = resolve_model(ctx.model, ctx.config.get("registry"))
    client = LLMClient(entry)
    width, height = int(info.get("width") or 0), int(info.get("height") or 0)

    dense_ok = False
    if not video_cfg.get("no_propagation"):
        try:
            from ..vision import sam2_video

            dense_ok = sam2_video.available(sam2_cfg.get("checkpoint_dir"))
        except ImportError:
            dense_ok = False

    mode = "dense"
    if dense_ok:
        try:
            nodes, assign, stride = _dense_associate(
                ctx, frame_graphs, client, width, height, video_cfg, sam2_cfg)
        except Exception as exc:  # 传播失败不拖垮 pipeline，降级为稀疏关联
            ctx.state.setdefault("warnings", []).append(
                f"SAM2 video propagation failed, downgraded to sparse association: {exc}")
            nodes, assign = _sparse_associate(ctx, frame_graphs, client, width, height)
            mode, stride = "sparse", None
    else:
        nodes, assign = _sparse_associate(ctx, frame_graphs, client, width, height)
        mode, stride = "sparse", None

    ctx.state["tracks"] = nodes
    ctx.state["entity_assign"] = assign
    ctx.state["track_mode"] = mode

    n_masked = sum(1 for nd in nodes if any(r.get("mask_rle") for r in nd["track"]))
    total_regions = sum(len(nd["track"]) for nd in nodes)
    if mode == "dense":
        ctx.state["_last_summary"] = (
            f"identity association: {len(nodes)} objects (SAM2 dense propagation, stride={stride}, "
            f"mask track {n_masked}/{len(nodes)}, {total_regions} frame regions total)")
    else:
        ctx.state["_last_summary"] = (
            f"identity association: {len(nodes)} objects (sparse association: keyframe coarse boxes, "
            f"SAM2 disabled, {total_regions} frame regions total)")
    ctx.state["_last_output"] = {
        "mode": mode,
        "nodes": [{"uid": nd["uid"], "name": nd["name"],
                   "label": nd["labels"].most_common(1)[0][0],
                   "track_len": len(nd["track"])} for nd in nodes]}
    return ctx


# ------------------------------------------------------------------ dense mode
def _dense_associate(ctx, frame_graphs, client, width, height, video_cfg, sam2_cfg):
    from ..vision import rle as rle_codec
    from ..vision.sam2_video import VideoTracker

    tracker = VideoTracker(
        ctx.source_file,
        stride=int(video_cfg.get("propagate_stride", 1)),
        device=sam2_cfg.get("device", "auto"),
        checkpoint_dir=sam2_cfg.get("checkpoint_dir"))
    mask_stride = int(video_cfg.get("mask_stride", 1))

    next_uid = [1]
    nodes_by_obj: dict[int, dict] = {}
    assign: dict[tuple[int, str], int] = {}
    # dense_idx → {obj_id: (bbox, rle)}；raw mask 只保留当前关键帧用于匹配
    regions: dict[int, dict[int, tuple]] = {}

    def _ingest(seg) -> None:
        """流式消费传播结果：边传播边 RLE 压缩，raw mask 不落地。"""
        for d_idx, per_obj in seg:
            entry = {}
            for obj_id, mask in per_obj.items():
                if mask is None:
                    continue
                bbox = _mask_bbox(mask)
                if bbox is None:
                    continue
                keep_rle = (d_idx % mask_stride == 0)
                entry[obj_id] = (bbox, rle_codec.encode_mask(mask) if keep_rle else None)
            regions[d_idx] = entry

    def _register(det: dict, kf: dict, d_idx: int, obj_id: Optional[int] = None) -> Optional[int]:
        """精确定位 + 注册（或重新锚定）一个对象；返回 obj_id。"""
        r = _locate_one(client, kf["path"], det, width, height)
        point = None
        if r:
            point = r["point"] or (r["box"][0] + r["box"][2] / 2,
                                   r["box"][1] + r["box"][3] / 2)
        elif det.get("box"):  # 精确定位失败退回粗框中心
            b = det["box"]
            point = (b[0] + b[2] / 2, b[1] + b[3] / 2)
        if point is None:
            return None
        oid = obj_id if obj_id is not None else next_uid[0]
        mask = tracker.add_object(oid, d_idx, point)
        if obj_id is None:
            nodes_by_obj[oid] = _new_node(oid, det, next_uid)
        if mask is not None:
            bbox = _mask_bbox(mask)
            regions.setdefault(d_idx, {})[oid] = (
                bbox, rle_codec.encode_mask(mask))
        return oid

    prev_dense: Optional[int] = None
    for fi, fg in enumerate(frame_graphs):
        kf = fg["kf"]
        d_idx = tracker.dense_index_of(kf["frame"])
        if nodes_by_obj and prev_dense is not None and d_idx > prev_dense:
            _ingest(tracker.propagate(prev_dense, d_idx - prev_dense))

        current = regions.get(d_idx, {})  # obj_id → (bbox, rle)
        detections = fg["entities"]
        matched_det: set[int] = set()
        matched_obj: set[int] = set()

        # ⓪ 名字唯一双向匹配优先：VLM 被要求跨帧使用稳定实体名，名字在
        #    检测侧与节点侧都唯一时直接对上（IoU 贪心可能把检测错配给
        #    邻近对象的传播 mask，造成重复建节点）；传播 mask 丢失或与
        #    检测粗框完全脱节（漂移）时用本帧检测重新锚定
        det_name_count = Counter(det["name"] for det in detections)
        node_name_count = Counter(nd["name"] for nd in nodes_by_obj.values())
        node_of_name = {nd["name"]: oid for oid, nd in nodes_by_obj.items()
                        if node_name_count[nd["name"]] == 1}
        for i, det in enumerate(detections):
            if det_name_count[det["name"]] != 1:
                continue
            obj_id = node_of_name.get(det["name"])
            if obj_id is None or obj_id in matched_obj:
                continue
            reg = current.get(obj_id)
            drifted = (reg is None or (det.get("box")
                                       and _iou(det["box"], reg[0]) < _IOU_MATCH_NAMED))
            if drifted and _register(det, kf, d_idx, obj_id=obj_id) is None:
                continue
            matched_det.add(i)
            matched_obj.add(obj_id)
            _merge_det(nodes_by_obj[obj_id], det)
            assign[(fi, det["name"])] = obj_id

        # ① 剩余检测与传播 mask 做 IoU 贪心匹配
        candidates = []
        for i, det in enumerate(detections):
            if i in matched_det or not det.get("box"):
                continue
            for obj_id, (bbox, _) in current.items():
                if obj_id in matched_obj:
                    continue
                iou = _iou(det["box"], bbox)
                named = det["name"] == nodes_by_obj[obj_id]["name"]
                if iou >= _IOU_MATCH or (named and iou >= _IOU_MATCH_NAMED):
                    candidates.append((iou + (0.05 if named else 0.0), i, obj_id))
        candidates.sort(reverse=True)
        for _, i, obj_id in candidates:
            if i in matched_det or obj_id in matched_obj:
                continue
            matched_det.add(i)
            matched_obj.add(obj_id)
            _merge_det(nodes_by_obj[obj_id], detections[i])
            assign[(fi, detections[i]["name"])] = obj_id

        # IoU 未命中但实体名对上的对象 → 重新锚定（传播丢失/漂移都由该帧
        # 检测重新校正，不重复建节点）；真正的新对象 → 注册
        unmatched_by_name = {nodes_by_obj[o]["name"]: o for o in nodes_by_obj
                             if o not in matched_obj}
        news = [(i, det) for i, det in enumerate(detections) if i not in matched_det]
        for i, det in news:
            if det["name"] in unmatched_by_name:
                obj_id = unmatched_by_name.pop(det["name"])
                if _register(det, kf, d_idx, obj_id=obj_id) is not None:
                    _merge_det(nodes_by_obj[obj_id], det)
                    assign[(fi, det["name"])] = obj_id
            else:
                obj_id = _register(det, kf, d_idx)
                if obj_id is not None:
                    assign[(fi, det["name"])] = obj_id
        prev_dense = d_idx

    if nodes_by_obj and prev_dense is not None and prev_dense < tracker.num_frames - 1:
        _ingest(tracker.propagate(prev_dense, None))  # 尾段传播到片尾

    # regions → 每个对象的时间序 track
    for d_idx in sorted(regions):
        meta = tracker.frames_meta[d_idx]
        for obj_id, (bbox, rle) in regions[d_idx].items():
            node = nodes_by_obj.get(obj_id)
            if node is None:
                continue
            node["track"].append({"frame": meta["frame"], "time": meta["time"],
                                  "bbox": bbox, "mask_rle": rle})
    nodes = [nodes_by_obj[o] for o in sorted(nodes_by_obj)]
    return nodes, assign, tracker.stride


# ----------------------------------------------------------------- sparse mode
def _sparse_associate(ctx, frame_graphs, client, width, height):
    next_uid = [1]
    nodes: list[dict] = []
    assign: dict[tuple[int, str], int] = {}
    last_box: dict[int, list] = {}

    def _label_of(node):
        return node["labels"].most_common(1)[0][0]

    for fi, fg in enumerate(frame_graphs):
        kf = fg["kf"]
        taken: set[int] = set()
        news = []
        for det in fg["entities"]:
            # ① 稳定实体名直接对上；② 同 label + 粗框 IoU 贪心
            hit = next((nd for nd in nodes
                        if nd["uid"] not in taken and nd["name"] == det["name"]), None)
            if hit is None and det.get("box"):
                cands = [(nd, _iou(det["box"], last_box.get(nd["uid"], [0, 0, 0, 0])))
                         for nd in nodes
                         if nd["uid"] not in taken and _label_of(nd) == det["label"]]
                cands = [(nd, s) for nd, s in cands if s >= 0.1]
                if cands:
                    hit = max(cands, key=lambda c: c[1])[0]
            if hit is not None:
                taken.add(hit["uid"])
                _merge_det(hit, det)
                assign[(fi, det["name"])] = hit["uid"]
                if det.get("box"):
                    hit["track"].append({"frame": kf["frame"], "time": kf["time"],
                                         "bbox": det["box"], "mask_rle": None})
                    last_box[hit["uid"]] = det["box"]
            else:
                news.append(det)

        # 新对象：首次出现帧做一次精确定位（并行），粗框兜底
        with ThreadPoolExecutor(max_workers=4) as pool:
            located = list(pool.map(
                lambda d: _locate_one(client, kf["path"], d, width, height), news))
        for det, r in zip(news, located):
            node = _new_node(next_uid[0], det, next_uid)
            box = (r["box"] if r else None) or det.get("box")
            if box:
                node["track"].append({"frame": kf["frame"], "time": kf["time"],
                                      "bbox": box, "mask_rle": None})
                last_box[node["uid"]] = box
            nodes.append(node)
            assign[(fi, det["name"])] = node["uid"]
    return nodes, assign
