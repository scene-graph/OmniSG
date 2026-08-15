"""Pointcloud pipeline, steps 5-6: 关系推断 + 建图（M5 路线A）。

pc_relations —— 双层谓词（精度原则：能几何判定的绝不问 VLM）：
  ① 几何层（确定性规则，按 3DSSG 定义，场景坐标系 z-up）：
     supported by / standing on（支撑：footprint 重叠 + 竖直接触）、
     attached to（与墙状实例贴合）、inside、close by、
     bigger/smaller than、higher/lower than（支撑同胞间的比较）、
     left/right/front/behind（同层同胞的场景系方位，A left B = A 在 B 左侧）
  ② 语义层（VLM 仲裁，可选 config pointcloud.semantic_relations）：
     对已有接触关系（support/attached）渲染两实体共视 crop，让 VLM 在
     3DSSG 语义谓词子集（lying on / hanging on / leaning against …）中精化；
     答 none 保持几何谓词。
  谓词双粒度与图像/文本一致：predicate = 3DSSG 定义（评测可对标），
  raw_predicate = 自然语言表达（"to the left of"、VLM 的自由短语）。

pc_build_graph —— 组装 SceneGraph（pc_segment grounding：竖直朝上 OBB，
rotation=[yaw]；点索引写 sidecar npz），并落盘 viewer 用的二进制 artifacts
（points.bin float32 xyz / colors.bin uint8 rgb / instances.bin uint16 逐点
节点号+1，0=未分配），JSON 不装大数组。
"""
from __future__ import annotations

from pathlib import Path

from ..core.context import PipelineContext
from ..core.registry import register
from ..core.schema import (Box3D, Edge, Meta, Node, PCSegmentGrounding,
                           SceneGraph)
from ..llm import LLMClient, resolve_model

# 3DSSG 谓词 → 自然语言 raw 变体
RAW_PRED = {
    "supported by": "on", "standing on": "standing on",
    "lying on": "lying on top of", "attached to": "mounted on",
    "close by": "next to", "inside": "inside",
    "bigger than": "bigger than", "smaller than": "smaller than",
    "higher than": "higher than", "lower than": "lower than",
    "left": "to the left of", "right": "to the right of",
    "front": "in front of", "behind": "behind",
    "hanging on": "hanging on", "leaning against": "leaning against",
    "connected to": "connected to", "part of": "part of",
    "belonging to": "belonging to", "build in": "built into",
    "standing in": "standing in", "lying in": "lying in",
    "hanging in": "hanging in", "cover": "covering",
}

# VLM 语义精化允许的谓词（3DSSG 语义子集）
_SEMANTIC_PREDS = ["standing on", "lying on", "hanging on", "leaning against",
                   "build in", "standing in", "lying in", "hanging in",
                   "cover", "connected to", "part of", "belonging to"]

SEMANTIC_SYSTEM = """\
You refine a 3d relation between two object instances in a rendered indoor
point-cloud view (dotted look is normal). Geometry already established that
the subject is in contact with / supported by the object; decide whether a
more specific predicate applies.

Return ONLY a JSON object:
{"predicate": "one of the allowed predicates, or 'none'",
 "raw_predicate": "free-form natural phrase, e.g. 'leaning against'"}

Allowed predicates: {preds}
Answer "none" unless the image clearly supports a more specific predicate."""

SEMANTIC_USER = """Refine this 3d relation. Respond with JSON only.

Subject: {subject} ({s_label})
Object: {object} ({o_label})
Geometric predicate: "{pred}\""""

_STRUCTURAL = {"floor", "wall", "ceiling"}


def _stats(data, instances):
    """每实例的几何量（AABB/质心/体积/footprint/墙地判定）。"""
    import numpy as np

    from ..vision import pointcloud as pc

    out = []
    for inst in instances:
        pts = data["points"][inst["point_idx"]]
        mn, mx = pts.min(axis=0), pts.max(axis=0)
        size = mx - mn
        label = inst.get("label") or inst.get("hint") or ""
        wall_like = (label == "wall"
                     or (size[2] > 1.2 and min(size[0], size[1])
                         < 0.2 * max(size[0], size[1])))
        floor_like = (label == "floor"
                      or (size[2] < 0.25
                          and size[0] * size[1] > 0.5 * float(
                              (data["points"].max(0) - data["points"].min(0))[:2].prod())))
        out.append({
            "pts": pts, "min": mn, "max": mx,
            "centroid": pts.mean(axis=0),
            "size": size, "volume": float(np.prod(np.maximum(size, 1e-3))),
            "obb": pc.upright_obb(pts),
            "wall_like": bool(wall_like), "floor_like": bool(floor_like),
        })
    return out


@register("pc_relations")
def pc_relations(ctx: PipelineContext) -> PipelineContext:
    import numpy as np

    from ..vision import pointcloud as pc

    data = ctx.state.get("pc")
    instances = ctx.state.get("instances")
    if data is None or instances is None:
        raise ValueError("pc_relations requires pc + instances")
    cfg = ctx.config.get("pointcloud") or {}
    n = len(instances)
    st = _stats(data, instances)
    ctx.state["inst_stats"] = st
    edges: list[dict] = []

    def add(s, p, o, conf=1.0, raw=None):
        edges.append({"subject": s, "object": o, "predicate": p,
                      "raw_predicate": raw or RAW_PRED.get(p, p),
                      "confidence": conf})

    # ① 支撑：A 底面与 B 在 A footprint 内的顶面竖直接触 + 覆盖率
    parent = [None] * n
    for a in range(n):
        best, best_ov = None, 0.0
        for b in range(n):
            if a == b or (st[a]["wall_like"] and st[b]["wall_like"]):
                continue  # 墙-墙不构成支撑（相邻墙 footprint 会假重叠）
            ov = pc.footprint_overlap(st[a]["pts"], st[b]["pts"])
            if ov < 0.25 or st[b]["min"][2] > st[a]["min"][2] + 0.05:
                continue
            under = st[b]["pts"]
            # B 在 A footprint 范围内的最高点 ≈ 接触面高度
            in_fp = ((under[:, 0] >= st[a]["min"][0] - 0.05)
                     & (under[:, 0] <= st[a]["max"][0] + 0.05)
                     & (under[:, 1] >= st[a]["min"][1] - 0.05)
                     & (under[:, 1] <= st[a]["max"][1] + 0.05)
                     & (under[:, 2] <= st[a]["min"][2] + 0.05))
            if not in_fp.any():
                continue
            top = float(under[in_fp][:, 2].max())
            if abs(float(st[a]["min"][2]) - top) <= 0.12 and ov > best_ov:
                best, best_ov = b, ov
        if best is not None:
            parent[a] = best
            if st[a]["wall_like"]:
                pred = "attached to"  # 3DSSG 语义：墙"attached to"地板
            elif st[best]["floor_like"]:
                pred = "standing on"
            else:
                pred = "supported by"
            add(a, pred, best, conf=round(best_ov, 2))

    supported_pairs = {(e["subject"], e["object"]) for e in edges}

    # ② attached to：与墙状实例贴合（无支撑关系时）
    for a in range(n):
        if parent[a] is not None:
            continue
        for b in range(n):
            if a == b or not st[b]["wall_like"] or st[a]["wall_like"]:
                continue
            gap = pc.aabb_distance(st[a]["min"], st[a]["max"],
                                   st[b]["min"], st[b]["max"])
            if gap <= 0.05:
                add(a, "attached to", b)
                break

    related = supported_pairs | {(e["subject"], e["object"]) for e in edges}

    # ③ inside / close by（结构件之外的实体对）
    for a in range(n):
        for b in range(n):
            if a == b or (a, b) in related or (b, a) in related:
                continue
            inside = ((st[a]["pts"] >= st[b]["min"] - 0.02).all(axis=1)
                      & (st[a]["pts"] <= st[b]["max"] + 0.02).all(axis=1))
            if inside.mean() >= 0.9 and st[a]["volume"] < 0.5 * st[b]["volume"]:
                add(a, "inside", b)
                related.add((a, b))
    # close by：非结构件（墙/地板与一切都"近"）、距离门控、且每实体只保留
    # 最近的 K 个邻居（密集房间里 0.5m 内的实体对是 O(n²) 的，全发边没法看）
    close_cands = []
    for a in range(n):
        for b in range(a + 1, n):
            if (a, b) in related or (b, a) in related:
                continue
            if (st[a]["floor_like"] or st[b]["floor_like"]
                    or st[a]["wall_like"] or st[b]["wall_like"]):
                continue
            gap = pc.aabb_distance(st[a]["min"], st[a]["max"],
                                   st[b]["min"], st[b]["max"])
            if gap <= float(cfg.get("close_by_dist", 0.5)):
                close_cands.append((gap, a, b))
    close_cands.sort()
    max_close = int(cfg.get("close_by_max_per_node", 3))
    close_count = [0] * n
    for gap, a, b in close_cands:
        if close_count[a] < max_close and close_count[b] < max_close:
            add(a, "close by", b)
            close_count[a] += 1
            close_count[b] += 1

    # ④ 支撑同胞间：比较级 + 场景系方位（3DSSG 定义：A left B = A 在 B 左侧）。
    #    只对空间上确实相邻的同胞发（水平距 ≤ comparative_dist）——密集房间
    #    30+ 个实体都站在地板上，无门控会 O(n²) 爆炸
    if bool(cfg.get("comparatives", True)):
        comp_dist = float(cfg.get("comparative_dist", 1.5))
        for a in range(n):
            for b in range(a + 1, n):
                if parent[a] is None or parent[a] != parent[b]:
                    continue
                delta = st[a]["centroid"][:2] - st[b]["centroid"][:2]
                if float(np.linalg.norm(delta)) > comp_dist:
                    continue
                va, vb = st[a]["volume"], st[b]["volume"]
                if va >= 2 * vb:
                    add(a, "bigger than", b)
                elif vb >= 2 * va:
                    add(a, "smaller than", b)
                dz = float(st[a]["centroid"][2] - st[b]["centroid"][2])
                if dz >= 0.3:
                    add(a, "higher than", b)
                elif dz <= -0.3:
                    add(a, "lower than", b)
                if abs(dz) < 0.5:
                    if abs(delta[0]) >= abs(delta[1]) and abs(delta[0]) >= 0.2:
                        add(a, "right" if delta[0] > 0 else "left", b)
                    elif abs(delta[1]) >= 0.2:
                        add(a, "front" if delta[1] > 0 else "behind", b)

    # ⑤ 语义精化：接触关系交给 VLM 在 3DSSG 语义子集中细化（mock 返回 none）
    refined = 0
    if bool(cfg.get("semantic_relations", True)):
        entry = resolve_model(ctx.model, ctx.config.get("registry"))
        client = LLMClient(entry)
        for e in edges:
            if e["predicate"] not in ("supported by", "attached to"):
                continue
            crop = _pair_crop(ctx, e["subject"], e["object"])
            if not crop:
                continue
            try:
                raw = client.chat_json(
                    SEMANTIC_SYSTEM.replace("{preds}", ", ".join(_SEMANTIC_PREDS)),
                    SEMANTIC_USER.format(
                        subject=f"instance {e['subject']}",
                        s_label=instances[e["subject"]].get("label", "?"),
                        object=f"instance {e['object']}",
                        o_label=instances[e["object"]].get("label", "?"),
                        pred=e["predicate"]),
                    images=[crop])
            except Exception:
                continue
            pred = (raw.get("predicate") or "none").strip().lower()
            if pred in _SEMANTIC_PREDS:
                e["predicate"] = pred
                e["raw_predicate"] = ((raw.get("raw_predicate") or "").strip()
                                      or RAW_PRED.get(pred, pred))
                refined += 1

    ctx.state["pc_edges"] = edges
    by_layer = sum(1 for e in edges if e["predicate"] in
                   ("supported by", "standing on", "attached to"))
    summary = (f"relation inference: {len(edges)} relations (support/contact {by_layer}, "
               f"geometric predicates per 3DSSG definitions")
    summary += f", VLM semantic refinement {refined})" if refined else ")"
    ctx.state["_last_summary"] = summary
    ctx.state["_last_output"] = {"edges": [
        {k: e[k] for k in ("subject", "predicate", "object", "raw_predicate")}
        for e in edges]}
    return ctx


def _pair_crop(ctx: PipelineContext, a: int, b: int):
    """两实例共视最佳视角的联合裁剪（供语义精化）。"""
    import numpy as np
    from PIL import Image

    views = ctx.state.get("views") or []
    instance_of_point = ctx.state.get("instance_of_point")
    if not views or instance_of_point is None:
        return None
    best_vi, best_score = None, 0
    for vi, v in enumerate(views):
        im = v["index_map"]
        pix = np.where(im >= 0, instance_of_point[np.clip(im, 0, None)], -1)
        ca, cb = int((pix == a).sum()), int((pix == b).sum())
        score = min(ca, cb)
        if score > best_score:
            best_vi, best_score = vi, score
    if best_vi is None or best_score < 50:
        return None
    im = views[best_vi]["index_map"]
    pix = np.where(im >= 0, instance_of_point[np.clip(im, 0, None)], -1)
    ys, xs = np.nonzero((pix == a) | (pix == b))
    h, w = pix.shape
    pad = 30
    box = (max(0, xs.min() - pad), max(0, ys.min() - pad),
           min(w, xs.max() + pad), min(h, ys.max() + pad))
    out = Path(ctx.state["pc_dir"]) / f"pair_{a}_{b}.jpg"
    with Image.open(views[best_vi]["path"]) as img:
        img.crop(box).save(out, quality=90)
    return str(out)


@register("pc_build_graph")
def pc_build_graph(ctx: PipelineContext) -> PipelineContext:
    import numpy as np

    data = ctx.state.get("pc")
    instances = ctx.state.get("instances")
    pc_edges = ctx.state.get("pc_edges")
    st = ctx.state.get("inst_stats")
    if data is None or instances is None or pc_edges is None:
        raise ValueError("pc_build_graph requires pc + instances + pc_edges")
    pc_dir = Path(ctx.state["pc_dir"])

    # viewer 二进制 artifacts + 点索引 sidecar
    points = data["points"].astype(np.float32)
    colors = (data["colors"] if data["colors"] is not None
              else np.full((len(points), 3), 150, dtype=np.uint8))
    inst_arr = np.zeros(len(points), dtype=np.uint16)  # 0 = 未分配
    npz_payload = {}
    for i, inst in enumerate(instances):
        inst_arr[inst["point_idx"]] = i + 1
        npz_payload[f"n{i}"] = inst["point_idx"].astype(np.uint32)
    points.tofile(pc_dir / "points.bin")
    colors.astype(np.uint8).tofile(pc_dir / "colors.bin")
    inst_arr.tofile(pc_dir / "instances.bin")
    faces = data.get("faces")
    if faces is not None:  # viewer 实心三角网格渲染（索引只引用原始顶点）
        faces.astype(np.uint32).tofile(pc_dir / "faces.bin")
    np.savez_compressed(pc_dir / "instances.npz", **npz_payload)
    uri = f"{pc_dir.name}/instances.npz"

    nodes = []
    for i, inst in enumerate(instances):
        obb = st[i]["obb"]
        nodes.append(Node(
            id=f"n{i}",
            label=inst.get("label") or "object",
            raw_label=inst.get("raw_label"),
            attributes=inst.get("attributes") or [],
            grounding=PCSegmentGrounding(
                bbox3d=Box3D(center=[round(c, 3) for c in obb["center"]],
                             size=[round(s, 3) for s in obb["size"]],
                             rotation=[round(obb["yaw"], 4)]),  # [yaw] z 轴弧度
                point_indices_uri=uri),
        ))
    edges = []
    for e in pc_edges:
        edges.append(Edge(id=f"e{len(edges)}",
                          subject=f"n{e['subject']}", object=f"n{e['object']}",
                          predicate=e["predicate"],
                          raw_predicate=e.get("raw_predicate"),
                          confidence=float(e.get("confidence", 1.0))))
    ctx.graph = SceneGraph(
        meta=Meta(modality="pointcloud", source_file=ctx.source_file,
                  pipeline=[s.op for s in ctx.steps], model=ctx.model),
        nodes=nodes, edges=edges)
    ctx.state["_last_summary"] = (
        f"graph assembly: {len(nodes)} nodes / {len(edges)} edges; OBB + point-index sidecar "
        f"and viewer binaries written to {pc_dir.name}/")
    ctx.state["_last_output"] = None
    return ctx
