"""Pointcloud pipeline, step 3: 3D 实例分割（M5 路线A，三后端级联）。

config pointcloud.seg 选择后端（默认 auto）：
  gt        —— 3RScan 标注点云的 objectId（上限模式：把分割误差与命名/关系
               误差解耦，评测迭代用）
  sam3      —— "2D 基础模型搬 3D"：VLM 场景盘点出概念清单 → SAM3 在各渲染
               视角逐概念分割 → 像素→点映射反投影成 3D 点集 → 跨视角点集
               IoU 贪心融合（多视角投票抑制单视角误差）。Mac 上不依赖任何
               CUDA-only 的 3D 网络，SAM3 概念分割质量已在图像模态验证
  geometric —— 兜底：地面 slab 提取 + DBSCAN 聚类（无模型、确定性，
               mock/离线测试用）
  auto = gt（有标注）> sam3（权重就绪）> geometric
"""
from __future__ import annotations

from pathlib import Path

from ..core.context import PipelineContext
from ..core.registry import register
from ..llm import LLMClient, resolve_model

INVENTORY_SYSTEM = """\
You are a 3D scene analyst. You see several rendered views of one indoor
point-cloud scan. List the distinct object concepts present in the scene.

Return ONLY a JSON object:
{"concepts": ["floor", "wall", "table", ...]}

Rules:
- lowercase singular nouns, one per distinct object CLASS (not per instance);
- include architectural elements (floor, wall, door, window) when visible;
- 5-25 concepts; only what is clearly visible."""

INVENTORY_USER = """List the object concepts in this scene inventory. Respond with JSON only."""

_MIN_INSTANCE_POINTS = 60


@register("pc_instance_seg")
def pc_instance_seg(ctx: PipelineContext) -> PipelineContext:
    import numpy as np

    data = ctx.state.get("pc")
    if data is None:
        raise ValueError("pc_instance_seg requires pc (run pc_load first)")
    cfg = ctx.config.get("pointcloud") or {}
    mode = str(cfg.get("seg", "auto"))

    sam3_ready = False
    try:
        from ..vision import sam3_backend  # noqa: F401

        sam3_cfg = ctx.config.get("sam3") or {}
        sam3_ready = (Path(sam3_cfg.get("checkpoint_dir") or "checkpoints/sam3")
                      / "config.json").exists()
    except ImportError:
        pass

    if mode == "auto":
        if data["gt_instance"] is not None:
            mode = "gt"
        elif sam3_ready:
            mode = "sam3"
        else:
            mode = "geometric"

    if mode == "gt":
        instances = _seg_gt(data)
    elif mode == "sam3":
        instances = _seg_sam3(ctx, data, cfg)
        if not instances:  # SAM3 一无所获时降级，绝不静默输出空图
            fb = "gt" if data["gt_instance"] is not None else "geometric"
            ctx.state.setdefault("warnings", []).append(
                f"SAM3 multi-view segmentation detected no instances (concept list: "
                f"{ctx.state.get('scene_concepts')}), fell back to {fb}")
            instances = _seg_gt(data) if fb == "gt" else _seg_geometric(data, cfg)
            mode = f"sam3→{fb}"
    else:
        instances = _seg_geometric(data, cfg)

    # 统一后处理：过滤小实例、构建逐点实例映射
    instances = [inst for inst in instances
                 if len(inst["point_idx"]) >= _MIN_INSTANCE_POINTS]
    instance_of_point = np.full(len(data["points"]), -1, dtype=np.int32)
    for i, inst in enumerate(instances):
        inst["id"] = i
        instance_of_point[inst["point_idx"]] = i
    ctx.state["instances"] = instances
    ctx.state["instance_of_point"] = instance_of_point
    ctx.state["seg_mode"] = mode

    covered = float((instance_of_point >= 0).mean())
    notes = {"gt": "GT annotations (upper-bound mode)",
             "sam3": "SAM3 multi-view concept segmentation + cross-view fusion",
             "geometric": "geometric clustering (ground extraction + DBSCAN)"}
    if mode.startswith("sam3→"):
        mode_note = f"SAM3 detected nothing, fell back to {notes[mode.split('→')[1]]}"
    else:
        mode_note = notes[mode]
    ctx.state["_last_summary"] = (
        f"instance segmentation: {len(instances)} instances ({mode_note}, point coverage {covered:.0%})")
    ctx.state["_last_output"] = {
        "mode": mode, "num_instances": len(instances),
        "coverage": round(covered, 3),
        "instances": [{"id": i["id"], "points": int(len(i["point_idx"])),
                       "hint": i.get("hint")} for i in instances]}
    return ctx


def _seg_gt(data) -> list[dict]:
    import numpy as np

    gt = data["gt_instance"]
    labels = data.get("gt_labels") or {}
    instances = []
    for oid in np.unique(gt):
        if oid <= 0:  # 0 = 未标注
            continue
        idx = np.nonzero(gt == oid)[0]
        instances.append({"point_idx": idx, "hint": labels.get(int(oid))})
    return instances


def _seg_sam3(ctx: PipelineContext, data, cfg) -> list[dict]:
    import numpy as np

    from ..vision import pointcloud as pc
    from ..vision import sam3_backend

    views = ctx.state.get("views")
    if not views:
        raise ValueError("seg=sam3 requires rendered views (run pc_render_views)")
    sam3_cfg = ctx.config.get("sam3") or {}

    # ① VLM 场景盘点（2 个信息量最大的视角）
    entry = resolve_model(ctx.model, ctx.config.get("registry"))
    client = LLMClient(entry)
    probe = sorted(views, key=lambda v: -v["coverage"])[:2]
    raw = client.chat_json(INVENTORY_SYSTEM, INVENTORY_USER,
                           images=[v["path"] for v in probe])
    concepts = [str(c).strip().lower() for c in raw.get("concepts", []) if c][:25]
    ctx.state["scene_concepts"] = concepts

    # ② 逐概念 × 逐视角 SAM3 分割 → 反投影为 3D 点集候选
    seg_views = views[:int(cfg.get("seg_views", 5))] + [views[-1]]
    seg_views = list({v["name"]: v for v in seg_views}.values())
    candidates = []  # (concept, point_idx, score)
    for concept in concepts:
        for view in seg_views:
            insts = sam3_backend.segment_concept(
                view["path"], concept,
                # 渲染图不是真实照片，SAM3 置信度普遍偏低 → 专用阈值放宽
                score_threshold=float(cfg.get("sam3_score_threshold", 0.35)),
                device=sam3_cfg.get("device", "auto"),
                checkpoint_dir=sam3_cfg.get("checkpoint_dir"))
            for inst in insts:
                idx = pc.backproject_mask(inst["mask"], view["index_map"])
                if len(idx) >= _MIN_INSTANCE_POINTS:
                    candidates.append((concept, idx, float(inst["score"])))

    # ③ 跨视角融合：大候选优先，同概念 IoU≥0.25 并入（多视角同一物体），
    #    跨概念 IoU≥0.6 视为重复丢弃（同一物体两个概念都命中）
    candidates.sort(key=lambda c: -len(c[1]))
    merged: list[dict] = []
    for concept, idx, score in candidates:
        placed = False
        for inst in merged:
            inter = np.intersect1d(idx, inst["point_idx"], assume_unique=True)
            iou = len(inter) / (len(idx) + len(inst["point_idx"]) - len(inter))
            if inst["hint"] == concept and iou >= 0.25:
                inst["point_idx"] = np.union1d(inst["point_idx"], idx)
                placed = True
                break
            if inst["hint"] != concept and iou >= 0.6:
                placed = True  # 重复概念命中同一物体，保留先到的大者
                break
        if not placed:
            merged.append({"point_idx": idx, "hint": concept})
    return merged


def _seg_geometric(data, cfg) -> list[dict]:
    import numpy as np

    from ..vision import pointcloud as pc

    points = data["points"]
    extent = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
    eps = float(cfg.get("cluster_eps", max(0.04, extent * 0.012)))
    min_pts = int(cfg.get("cluster_min_points", 20))

    # 地面 slab：最低处水平薄层单独成实例（与家具接触也不粘连）
    z = points[:, 2]
    z_floor = float(np.percentile(z, 1))
    floor_mask = z < z_floor + 0.06
    instances = []
    if floor_mask.sum() >= _MIN_INSTANCE_POINTS:
        instances.append({"point_idx": np.nonzero(floor_mask)[0], "hint": "floor"})
    rest_idx = np.nonzero(~floor_mask)[0]
    if len(rest_idx):
        labels = pc.cluster_dbscan(points[rest_idx], eps=eps, min_points=min_pts)
        for lab in np.unique(labels):
            if lab < 0:
                continue
            instances.append({"point_idx": rest_idx[labels == lab], "hint": None})
    return instances
