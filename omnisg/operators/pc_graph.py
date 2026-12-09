"""Pointcloud pipeline, steps 5-6: relation inference + graph assembly (M5 route A).

pc_relations -- two-layer predicates (precision principle: never ask the VLM
for what geometry can decide):
  (1) Geometric layer (deterministic rules, per 3DSSG definitions, scene
      coordinate frame z-up):
      supported by / standing on (support: footprint overlap + vertical
      contact), attached to (flush against a wall-like instance), inside,
      close by, bigger/smaller than, higher/lower than (comparisons between
      support siblings), left/right/front/behind (scene-frame direction among
      same-level siblings, A left B = A is to the left of B)
  (2) Semantic layer (VLM arbitration, optional via config
      pointcloud.semantic_relations): for existing contact relations
      (support/attached), render a co-visible crop of both entities and let
      the VLM refine within the 3DSSG semantic predicate subset (lying on /
      hanging on / leaning against ...); an answer of none keeps the
      geometric predicate.
  Predicate dual granularity matches image/text: predicate = 3DSSG definition
  (benchmarkable in evaluation), raw_predicate = natural-language expression
  ("to the left of", the VLM's free-form phrase).

pc_build_graph -- assembles the SceneGraph (pc_segment grounding: upright OBB,
rotation=[yaw]; point indices go to a sidecar npz) and writes the viewer's
binary artifacts to disk (points.bin float32 xyz / colors.bin uint8 rgb /
instances.bin uint16 per-point node id+1, 0=unassigned); no large arrays in
the JSON.
"""
from __future__ import annotations

from pathlib import Path

from ..core.context import PipelineContext
from ..core.registry import register
from ..core.schema import (Box3D, Edge, Meta, Node, PCSegmentGrounding,
                           SceneGraph)
from ..llm import LLMClient, resolve_model

# 3DSSG predicate -> natural-language raw variant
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

# predicates allowed for VLM semantic refinement (3DSSG semantic subset)
_SEMANTIC_PREDS = ["standing on", "lying on", "hanging on", "leaning against",
                   "build in", "standing in", "lying in", "hanging in",
                   "cover", "connected to", "part of", "belonging to"]

SEMANTIC_SYSTEM = """\
You refine a 3d relation between two object instances in a rendered indoor
point-cloud view (dotted look is normal). Geometry already established that
the subject is in contact with / supported by the object; decide whether a
more specific predicate applies.

The image marks the SUBJECT with a RED box and the OBJECT with a BLUE box.
The colored header identifies each instance by ID and label. Follow this
subject-to-object direction when selecting the predicate.

Return ONLY a JSON object:
{"predicate": "one of the allowed predicates, or 'none'",
 "raw_predicate": "free-form natural phrase, e.g. 'leaning against'",
 "confidence": 0.85}

confidence must be a number from 0 to 1 expressing confidence in the selected
predicate based on visible evidence. Include confidence even for "none".

Allowed predicates: {preds}
Answer "none" unless the image clearly supports a more specific predicate."""

SEMANTIC_USER = """Refine this 3d relation. Respond with JSON only.

Subject: {subject} ({s_label})
Object: {object} ({o_label})
Geometric predicate: "{pred}\""""

_STRUCTURAL = {"floor", "wall", "ceiling"}


def _stats(data, instances):
    """Per-instance geometric quantities (AABB/centroid/volume/footprint/wall-floor test)."""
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
    method = (cfg.get("relationship_prediction") or {}).get("method", "original")
    if method == "physical_view_relate_anything":
        from .pc_relate_anything import predict_pointcloud_relate_anything
        return predict_pointcloud_relate_anything(ctx)
    if method == "physical_view_vlm":
        from .pc_relation_pipeline import predict_pointcloud_relations
        return predict_pointcloud_relations(ctx)
    if method != "original":
        raise ValueError(f"unknown 3D relationship prediction method: {method}")
    pair_cfg = cfg.get("physical_pair_scoring") or {}
    if bool(pair_cfg.get("enabled", True)):
        import json
        from ..vision.pc_pair_scoring import score_instance_pairs

        physical = score_instance_pairs(data["points"], instances, pair_cfg)
        ctx.state["pc_physical_pairs"] = physical
        pair_path = Path(ctx.state["pc_dir"]) / "physical_pair_scores.json"
        pair_path.parent.mkdir(parents=True, exist_ok=True)
        pair_path.write_text(json.dumps(physical, ensure_ascii=False, indent=2), encoding="utf-8")
    n = len(instances)
    st = _stats(data, instances)
    ctx.state["inst_stats"] = st
    edges: list[dict] = []

    def add(s, p, o, conf=1.0, raw=None):
        edges.append({"subject": s, "object": o, "predicate": p,
                      "raw_predicate": raw or RAW_PRED.get(p, p),
                      "confidence": conf})

    # (1) support: A's bottom face in vertical contact with B's top face within
    #     A's footprint + coverage ratio
    parent = [None] * n
    for a in range(n):
        best, best_ov = None, 0.0
        for b in range(n):
            if a == b or (st[a]["wall_like"] and st[b]["wall_like"]):
                continue  # wall-wall is never support (adjacent wall footprints falsely overlap)
            ov = pc.footprint_overlap(st[a]["pts"], st[b]["pts"])
            if ov < 0.25 or st[b]["min"][2] > st[a]["min"][2] + 0.05:
                continue
            under = st[b]["pts"]
            # B's highest point within A's footprint ~= contact-surface height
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
                pred = "attached to"  # 3DSSG semantics: wall "attached to" floor
            elif st[best]["floor_like"]:
                pred = "standing on"
            else:
                pred = "supported by"
            add(a, pred, best, conf=round(best_ov, 2))

    supported_pairs = {(e["subject"], e["object"]) for e in edges}

    # (2) attached to: flush against a wall-like instance (when no support relation)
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

    # (3) inside / close by (entity pairs excluding structural elements)
    for a in range(n):
        for b in range(n):
            if a == b or (a, b) in related or (b, a) in related:
                continue
            inside = ((st[a]["pts"] >= st[b]["min"] - 0.02).all(axis=1)
                      & (st[a]["pts"] <= st[b]["max"] + 0.02).all(axis=1))
            if inside.mean() >= 0.9 and st[a]["volume"] < 0.5 * st[b]["volume"]:
                add(a, "inside", b)
                related.add((a, b))
    # close by: non-structural only (wall/floor are "close" to everything),
    # distance-gated, and each entity keeps only its K nearest neighbors
    # (in a dense room, entity pairs within 0.5m are O(n^2); emitting all
    # edges is unreadable)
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

    # (4) between support siblings: comparatives + scene-frame direction (3DSSG
    #    definition: A left B = A is to the left of B). Only emitted for
    #    siblings genuinely adjacent in space (horizontal distance <=
    #    comparative_dist) -- in a dense room 30+ entities all stand on the
    #    floor, and without gating this explodes O(n^2)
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

    # (5) semantic refinement: contact relations go to the VLM for refinement
    #     within the 3DSSG semantic subset (mock returns none)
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
            confidence = raw.get("confidence")
            if (isinstance(confidence, bool)
                    or not isinstance(confidence, (int, float))
                    or not np.isfinite(confidence)
                    or not 0 <= confidence <= 1):
                continue
            if pred in _SEMANTIC_PREDS:
                e["predicate"] = pred
                e["confidence"] = float(confidence)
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
        {k: e[k] for k in ("subject", "predicate", "object", "raw_predicate", "confidence")}
        for e in edges]}
    return ctx


def geometric_pair_fallback(ctx: PipelineContext, pairs):
    """Apply existing geometric rules to failed-view pairs, without any VLM."""
    import copy

    wanted = {tuple(sorted((int(a), int(b)))) for a, b in pairs if a != b}
    if not wanted:
        return {"pairs": [], "edges": [], "vlm_calls": 0}
    child = copy.copy(ctx)
    child.state = dict(ctx.state)
    child.config = copy.deepcopy(ctx.config)
    cfg = child.config.setdefault("pointcloud", {})
    cfg["semantic_relations"] = False
    cfg["relationship_prediction"] = {"method": "original"}
    cfg["physical_pair_scoring"] = {"enabled": False}
    pc_relations(child)
    edges = [dict(e, source="geometric_fallback", fallback_reason="no_valid_view")
             for e in child.state["pc_edges"]
             if tuple(sorted((e["subject"], e["object"]))) in wanted]
    rows = [{"node_a": a, "node_b": b,
             "status": "predicted" if any(
                 tuple(sorted((e["subject"], e["object"]))) == (a, b)
                 for e in edges) else "no_geometric_relation"}
            for a, b in sorted(wanted)]
    return {"pairs": rows, "edges": edges, "vlm_calls": 0}


def _pair_crop(ctx: PipelineContext, a: int, b: int):
    """Best co-visible crop, with subject/object boxes and labeled header."""
    import numpy as np
    from PIL import Image, ImageDraw

    strategy = ((ctx.config.get("pointcloud") or {}).get("relationship_view_selection") or {}).get("method", "original")
    if strategy == "visibility_aware":
        from ..vision.relationship_views import relationship_pair_image
        return relationship_pair_image(ctx, a, b)
    if strategy != "original":
        raise ValueError(f"unknown relationship viewpoint strategy: {strategy}")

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
        crop = img.convert("RGB").crop(box)
    from ..vision.vlm_images import enlarge_crop
    original_size = crop.size
    crop = enlarge_crop(crop)
    scale_x, scale_y = crop.width / original_size[0], crop.height / original_size[1]
    instances = ctx.state.get("instances") or []
    annotations = []
    for ident, role, color in ((a, "SUBJECT", (220, 30, 30)),
                               (b, "OBJECT", (30, 90, 230))):
        yy, xx = np.nonzero(pix == ident)
        label = instances[ident].get("label") or instances[ident].get("hint") or "object"
        text = f"{role} n{ident}: {label}"
        annotations.append((xx, yy, color, text))
    # A separate header keeps labels readable even when the two boxes overlap.
    # pointcloud.relationship_prediction.label_font_px (default: PIL default font,
    # original look) sets a large TrueType header font that survives API downscaling.
    font_px = ((ctx.config.get("pointcloud") or {}).get("relationship_prediction") or {}).get("label_font_px")
    font, row_h, header_height, line_w = None, 24, 52, 3
    if font_px:
        from ..vision.vlm_images import label_font
        font = label_font(int(font_px))
        row_h = int(font_px) + 10
        header_height = 2 * row_h + 10
        line_w = max(3, int(font_px) // 8)
    probe = ImageDraw.Draw(crop)
    header_width = max(int(probe.textbbox((0, 0), row[3], font=font)[2]) + 16
                       for row in annotations)
    canvas = Image.new("RGB", (max(crop.width, header_width), crop.height + header_height), "white")
    canvas.paste(crop, (0, header_height))
    draw = ImageDraw.Draw(canvas)
    for row, (xx, yy, color, text) in enumerate(annotations):
        draw.text((8, 6 + row * row_h), text, fill=color, font=font)
        draw.rectangle((round((xx.min() - box[0]) * scale_x), round((yy.min() - box[1]) * scale_y) + header_height,
                        round((xx.max() - box[0]) * scale_x), round((yy.max() - box[1]) * scale_y) + header_height),
                       outline=color, width=line_w)
    canvas.save(out, quality=95)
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

    # viewer binary artifacts + point-index sidecar
    points = data["points"].astype(np.float32)
    colors = (data["colors"] if data["colors"] is not None
              else np.full((len(points), 3), 150, dtype=np.uint8))
    inst_arr = np.zeros(len(points), dtype=np.uint16)  # 0 = unassigned
    npz_payload = {}
    for i, inst in enumerate(instances):
        inst_arr[inst["point_idx"]] = i + 1
        npz_payload[f"n{i}"] = inst["point_idx"].astype(np.uint32)
    points.tofile(pc_dir / "points.bin")
    colors.astype(np.uint8).tofile(pc_dir / "colors.bin")
    inst_arr.tofile(pc_dir / "instances.bin")
    faces = data.get("faces")
    if faces is not None:  # viewer solid triangle-mesh rendering (indices into original vertices)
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
                             rotation=[round(obb["yaw"], 4)]),  # [yaw] radians about z-axis
                point_indices_uri=uri),
        ))
    edges = []
    for e in pc_edges:
        edges.append(Edge(id=f"e{len(edges)}",
                          subject=f"n{e['subject']}", object=f"n{e['object']}",
                          predicate=e["predicate"],
                          raw_predicate=e.get("raw_predicate"),
                          evidence=({k: e[k] for k in ("source", "pair_id", "fallback_reason") if k in e}
                                    if "source" in e else None),
                          confidence=float(e.get("confidence", 1.0))))
    ctx.graph = SceneGraph(
        meta=Meta(modality=ctx.modality, source_file=ctx.source_file,
                  pipeline=[s.op for s in ctx.steps], model=ctx.model),
        nodes=nodes, edges=edges)
    ctx.state["_last_summary"] = (
        f"graph assembly: {len(nodes)} nodes / {len(edges)} edges; OBB + point-index sidecar "
        f"and viewer binaries written to {pc_dir.name}/")
    ctx.state["_last_output"] = None
    return ctx
