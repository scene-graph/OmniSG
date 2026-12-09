"""Video modality, pure-VLM baseline: ONE call returns the whole video scene graph.

Paper baseline "GPT direct" (video): the SAME keyframes as the node-first main
line (same `video_keyframes` operator and settings) are sent in temporal order
in a single call; the VLM returns objects with a persistent id, one bbox_1000
per keyframe where the object is visible, and relations with the keyframes in
which they hold. No grounding, no dedup, no SAM2/SAM3 tracking, no temporal
aggregation / arbitration. The prompt is the image `vlm_direct_sg` prompt
extended with the temporal fields only.

Time ranges use the main line's keyframe convention: a run of consecutive
keyframes f0..f1 covers [t(f0), t(f1+1)] (clip end for the last keyframe).
"""
from __future__ import annotations

from ..core.context import PipelineContext
from ..core.registry import register
from ..core.schema import Edge, Meta, Node, SceneGraph, VideoFrameRegion, VideoTrackGrounding
from ..llm import LLMClient, resolve_model
from .image_ground import _image_size, _to_pixel_box

SYSTEM_PROMPT = """\
You are a scene graph parser for videos. You receive keyframes of ONE video in
temporal order. Identify the salient objects, track each physical object across
the keyframes with one persistent name, localize it in every keyframe where it is
visible, and give the relations between objects with the keyframes in which they hold.

Return ONLY a JSON object:
{
  "entities": [
    {
      "name": "unique handle for this physical object across the whole video, lowercase (person1, person2 for multiple instances)",
      "label": "open-vocabulary class, lowercase noun",
      "attributes": ["visible properties: color, state, clothing, ..."],
      "boxes": [{"frame": 0, "bbox_1000": [x0, y0, x1, y1]}]
    }
  ],
  "relations": [
    {"subject": "entity name", "predicate": "verb phrase or spatial relation, lowercase", "object": "entity name",
     "frames": [0, 1]}
  ]
}

Rules:
- Separate entity per instance; do not merge two people into one entity. The same physical
  object keeps the same name in every keyframe; a new object gets a new name.
- "boxes" has one entry per keyframe in which the object is visible (frame = keyframe index
  given in the prompt). bbox_1000 is one tight box around the visible extent of that instance
  in that keyframe; integers on a 0-1000 scale relative to image width/height,
  (x0, y0) = top-left, (x1, y1) = bottom-right.
- "frames" lists the keyframe indices in which the relation is visually evident.
- Only relations that are visually evident (interactions, spatial layout, part-of).
- Prefer informative relations over trivial ones; skip relations you are unsure about.
- Find as many nodes and relations as possible, with no more than 60 nodes and 100 relations; fewer for simple videos."""


def _user_prompt(keyframes: list[dict]) -> str:
    listing = "\n".join(f"- image {i + 1} = keyframe {kf['index']} at t={kf['time']:.1f} s"
                        for i, kf in enumerate(keyframes))
    return ("Parse this video into a scene graph with a bounding box for every object in every keyframe "
            f"where it is visible. The {len(keyframes)} images are the keyframes in temporal order:\n"
            f"{listing}\nRespond with JSON only.")


def _runs(frames: list[int]) -> list[list[int]]:
    runs: list[list[int]] = []
    for f in sorted(set(frames)):
        if runs and f == runs[-1][-1] + 1:
            runs[-1].append(f)
        else:
            runs.append([f])
    return runs


@register("vlm_direct_video_sg")
def vlm_direct_video_sg(ctx: PipelineContext) -> PipelineContext:
    keyframes = ctx.state.get("keyframes")
    if not keyframes:
        raise ValueError("vlm_direct_video_sg requires keyframes (run video_keyframes first)")
    info = ctx.state.get("video_info") or {}
    duration = float(info.get("duration") or keyframes[-1]["time"])
    entry = resolve_model(ctx.model, ctx.config.get("registry"))
    ctx.model = entry["name"]
    client = LLMClient(entry)
    retries = int((ctx.config.get("video") or {}).get("direct", {}).get("json_retry_count", 1))
    raw, last_exc = None, None
    for _ in range(retries + 1):
        try:
            raw = client.chat_json(SYSTEM_PROMPT, _user_prompt(keyframes),
                                   images=[kf["path"] for kf in keyframes])
            break
        except ValueError as exc:  # invalid JSON only; HTTP errors are not retried
            last_exc = exc
    if raw is None:
        raise RuntimeError(f"direct video scene graph call failed to return valid JSON: {last_exc}")

    entities = [e for e in raw.get("entities", []) if isinstance(e, dict)]
    relations = [r for r in raw.get("relations", []) if isinstance(r, dict)]
    width, height = _image_size(keyframes[0]["path"])
    kf_by_index = {kf["index"]: kf for kf in keyframes}
    n = len(keyframes)

    def t_end(f: int) -> float:
        return duration if f >= n - 1 else kf_by_index[f + 1]["time"]

    nodes, id_of, dropped_boxes = [], {}, 0
    for ent in entities:
        name = str(ent.get("name") or "").strip().lower()
        if not name or name in id_of:
            continue
        track = []
        for b in ent.get("boxes") or []:
            f = b.get("frame") if isinstance(b, dict) else None
            box = _to_pixel_box(b.get("bbox_1000") or [], width, height) if isinstance(b, dict) else None
            if not isinstance(f, int) or f not in kf_by_index or not box:
                dropped_boxes += 1
                continue
            if any(r.frame == kf_by_index[f]["frame"] for r in track):
                continue  # keep the first box per keyframe
            track.append(VideoFrameRegion(frame=kf_by_index[f]["frame"], time=kf_by_index[f]["time"], bbox=box))
        track.sort(key=lambda r: r.frame)
        frames = [kf["index"] for kf in keyframes if any(r.frame == kf["frame"] for r in track)]
        grounding = (VideoTrackGrounding(time_range=[kf_by_index[frames[0]]["time"], round(t_end(frames[-1]), 2)],
                                         track=track) if track else None)
        node_id = f"n{len(nodes)}"
        id_of[name] = node_id
        nodes.append(Node(id=node_id, track_id=name, label=str(ent.get("label") or name).strip().lower(),
                          attributes=[str(a) for a in ent.get("attributes") or [] if a], grounding=grounding))

    edges, dropped_rel = [], 0
    for rel in relations:
        s = id_of.get(str(rel.get("subject") or "").strip().lower())
        o = id_of.get(str(rel.get("object") or "").strip().lower())
        pred = str(rel.get("predicate") or "").strip().lower()
        frames = [f for f in (rel.get("frames") or []) if isinstance(f, int) and f in kf_by_index]
        if not s or not o or s == o or not pred or not frames:
            dropped_rel += 1
            continue
        for run in _runs(frames):
            edges.append(Edge(id=f"e{len(edges)}", subject=s, predicate=pred, object=o,
                              time_range=[kf_by_index[run[0]]["time"], round(t_end(run[-1]), 2)]))

    ctx.graph = SceneGraph(meta=Meta(modality="video", source_file=ctx.source_file,
                                     pipeline=[st.op for st in ctx.steps], model=ctx.model),
                           nodes=nodes, edges=edges)
    ctx.state["raw_parse"] = raw
    ctx.state["_last_summary"] = (f"single call over {n} keyframes: {len(entities)} objects -> {len(nodes)} nodes "
                                  f"({sum(1 for x in nodes if x.grounding)} boxed, {dropped_boxes} invalid boxes dropped), "
                                  f"{len(relations)} relations raw -> {len(edges)} temporal edges ({dropped_rel} dropped)")
    ctx.state["_last_output"] = raw
    return ctx
