"""Run the image node-first pipeline in independent keyframe directories."""
from __future__ import annotations
import copy
import json
import shutil
from dataclasses import asdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from ..core.registry import register


@register('per_frame_node_first')
def per_frame_node_first(ctx):
    from omnisg import parse
    keyframes = ctx.state.get('keyframes')
    if not keyframes:
        raise ValueError('per_frame_node_first requires keyframes')
    cfg = ctx.config.get('video') or {}
    source = Path(ctx.source_file)
    directory = Path(cfg.get('artifact_dir') or source.parent / (source.stem + '_omnisg'))
    directory.mkdir(parents=True, exist_ok=True)
    ctx.state['video_artifact_dir'] = str(directory)

    def parse_frame(kf):
        config = copy.deepcopy(ctx.config)
        image = config.setdefault('image', {})
        image['pipeline_mode'] = 'node_first_pairwise'
        settings = image.setdefault('node_first', {})
        # video.sam3_grounding overrides image.node_first.sam3_grounding for keyframes only
        # (lets the video main pipeline enable SAM3 without changing the image pipeline)
        if cfg.get('sam3_grounding'):
            settings['sam3_grounding'] = {**(settings.get('sam3_grounding') or {}), **cfg['sam3_grounding']}
        # video.supplemental_discovery likewise overrides image.node_first.supplemental_discovery
        # (image main line uses max_rounds 2, the frozen video config uses 1)
        if cfg.get('supplemental_discovery'):
            settings['supplemental_discovery'] = {**(settings.get('supplemental_discovery') or {}),
                                                  **cfg['supplemental_discovery']}
        # Fine naming (raw_label) is an image-graph feature; video tracks use label only.
        settings.setdefault('fine_naming', {'enabled': False})
        frame_dir = directory / 'node_first' / f"frame_{kf['frame']:06d}"
        cache_roots = cfg.get('node_first_cache_dirs') or ([cfg['node_first_cache_dir']]
                      if cfg.get('node_first_cache_dir') else [])
        cached = next((Path(p) / frame_dir.name for p in cache_roots
                       if (Path(p) / frame_dir.name).is_dir()), None)
        if cached and cached.is_dir() and not frame_dir.exists():
            # The image pipeline verifies source/config hashes before reuse.
            shutil.copytree(cached, frame_dir)
        frame_dir.mkdir(parents=True, exist_ok=True)
        settings['run_dir'] = str(frame_dir)
        config.pop('run_dir', None)
        if config.get('stop_after') or settings.get('stop_after'):
            raise ValueError('video keyframes require a complete node-first pipeline, without stop_after')
        steps = []
        def on_step(frame_ctx, record):
            steps.append(asdict(record))
            (frame_dir / 'video_frame_steps.json').write_text(json.dumps(steps, ensure_ascii=False, indent=2))
        if (frame_dir / '08_scene_graph.json').is_file() and not settings.get('force_stage') and not settings.get('force_stages'):
            # Reuse the completed graph snapshot, rather than regenerating path-dependent
            # visualization indices. Assembly validates source, config and input hashes.
            from ..core.context import PipelineContext, StepRecord
            from ..core.schema import SceneGraph
            from .image_node_first import _reuse
            frame_ctx = PipelineContext(modality='image', source_file=kf['path'],
                                        model=ctx.model, config=config)
            record = StepRecord(id='graph_assembly', op='node_first_graph_assembly')
            frame_ctx.steps = [record]
            snapshot = _reuse(frame_ctx, 'graph_assembly', '08_scene_graph.json', 'assembled_graph', False)
            graph = SceneGraph.model_validate(snapshot['data'])
            record.status = 'done'
            record.summary = frame_ctx.state.get('_last_summary')
            on_step(frame_ctx, record)
            (frame_dir / 'cache_reuse.json').write_text(json.dumps(
                {'source': str(cached) if cached else str(frame_dir),
                 'validation': 'image/config/assembly input hashes'}, indent=2))
        else:
            graph = parse(kf['path'], model=ctx.model, modality='image', config=config, on_step=on_step)
        graph.meta.source_file = kf['path']
        graph.to_json(str(frame_dir / 'scene_graph.json'))
        entities, skipped = [], []
        for node in graph.nodes:
            grounding = node.grounding
            if not grounding or grounding.type != 'image_region' or not grounding.bbox:
                skipped.append(node.id)
                continue
            entities.append(dict(name=node.id, label=node.label, attributes=node.attributes,
                box=list(grounding.bbox), mask_rle=grounding.mask_rle,
                referring_expression=node.referring_expression, grounding_complete=True))
        present = {e['name'] for e in entities}
        relations = [dict(subject=e.subject, predicate=e.predicate, object=e.object)
                     for e in graph.edges if e.subject in present and e.object in present]
        return dict(kf=kf, entities=entities, relations=relations,
                    skipped_ungrounded_nodes=skipped, run_dir=str(frame_dir), model=graph.meta.model)

    workers = max(1, min(int(cfg.get('frame_workers', 2)), len(keyframes)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        frames = list(pool.map(parse_frame, keyframes))
    ctx.state['frame_graphs'] = frames
    ctx.state['frame_pipeline_mode'] = 'node_first'
    ctx.model = frames[0]['model']
    (directory / 'frame_graphs.json').write_text(json.dumps(frames, ensure_ascii=False, indent=2))
    ctx.state['_last_summary'] = (f"node-first on {len(frames)} keyframes: "
        f"{sum(len(f['entities']) for f in frames)} grounded node observations, "
        f"{sum(len(f['relations']) for f in frames)} frame relations; {workers} frame workers")
    ctx.state['_last_output'] = {'pipeline_mode': 'node_first', 'frames': frames}
    return ctx
