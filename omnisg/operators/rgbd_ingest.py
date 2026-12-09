"""RGB-D ingestion feeding the shared 3D instance/geometry pipeline.

rgbd_load  -- original route: back-project a few frames, concatenate the points.
rgbd_tsdf  -- node-first route: TSDF-fuse the posed sequence into a vertex-coloured
              mesh, then hand the mesh to the unchanged point-cloud node-first
              operators (pc_render_views onwards), exactly as pc_load would.
"""
from pathlib import Path
import json
from ..core.registry import register


def _input_and_dir(ctx):
    """Resolve the RGB-D source (unpacking a .zip) and the artifact directory."""
    from ..vision.rgbd import unpack_rgbd_archive
    source = Path(ctx.source_file)
    base = source if source.is_dir() else source.parent
    cfg = ctx.config.get('pointcloud') or {}
    directory = Path(cfg.get('artifact_dir') or base.parent / (base.name + '_omnisg'))
    if source.suffix.lower() == '.zip':
        directory = Path(cfg.get('artifact_dir') or source.parent / (source.stem + '_omnisg'))
        source = unpack_rgbd_archive(source, directory / 'rgbd_input')
    return source, directory


@register('rgbd_load')
def rgbd_load(ctx):
    import numpy as np
    from ..vision.rgbd import load_rgbd
    source, directory = _input_and_dir(ctx)
    data = load_rgbd(str(source), ctx.config.get('rgbd'))
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / 'rgbd_pixel_mapping.npz', pixels=data.pop('rgbd_pixels'))
    (directory / 'rgbd_camera.json').write_text(json.dumps({'frames': data['rgbd_frames'], 'intrinsics': data['intrinsics'], 'depth_scale': data['depth_scale'], 'coordinate_frame': 'world, metres, Z up', 'static_scene_fusion': True}, indent=2))
    ctx.state['pc'] = data
    ctx.state['pc_dir'] = str(directory)
    ctx.state['_last_summary'] = f"backprojected {len(data['rgbd_frames'])} aligned RGB-D frames into {len(data['points'])} metric points"
    ctx.state['_last_output'] = {'num_points': len(data['points']), 'frames': len(data['rgbd_frames']), 'coordinate_frame': 'world_z_up'}
    return ctx


@register('rgbd_tsdf')
def rgbd_tsdf(ctx):
    """TSDF mesh reconstruction; afterwards the context looks like pc_load on that mesh.

    ctx.source_file is switched to the reconstructed mesh so that every later
    point-cloud operator (renderer lookup, artifact paths, graph meta) treats it as
    an ordinary vertex-coloured mesh input; the original RGB-D source is kept in
    ctx.state['rgbd_source'].
    """
    import open3d as o3d
    from ..vision import pointcloud as pc
    from ..vision.rgbd_tsdf import reconstruct_mesh
    source, directory = _input_and_dir(ctx)
    rgbd_cfg = ctx.config.get('rgbd') or {}
    mesh, report = reconstruct_mesh(str(source), rgbd_cfg.get('tsdf'))
    mesh_dir = directory / 'tsdf'
    mesh_dir.mkdir(parents=True, exist_ok=True)
    mesh_path = mesh_dir / 'tsdf_mesh.ply'
    if not o3d.io.write_triangle_mesh(str(mesh_path), mesh, write_ascii=False,
                                      write_vertex_normals=False, write_vertex_colors=True):
        raise RuntimeError(f'failed to write TSDF mesh: {mesh_path}')
    report['mesh_path'] = str(mesh_path)
    report['rgbd_source'] = str(source)
    (mesh_dir / 'tsdf_report.json').write_text(json.dumps(report, indent=2))
    cfg = ctx.config.get('pointcloud') or {}
    # Never thin the mesh: vertex subsampling would drop the faces the node-first
    # pipeline needs. Mesh size is controlled by rgbd.tsdf.voxel_size instead.
    data = pc.load_pointcloud(str(mesh_path),
                              max_points=max(int(cfg.get('max_points', 400_000)), len(mesh.vertices)),
                              densify_to=int(cfg.get('densify_points', 0)))
    if data.get('faces') is None:
        raise RuntimeError('TSDF mesh lost its faces on reload')
    ctx.state['rgbd_source'] = str(ctx.source_file)
    ctx.source_file = str(mesh_path)
    ctx.state['pc'] = data
    ctx.state['pc_dir'] = str(directory)
    ctx.state['tsdf_report'] = report
    ctx.state['_last_summary'] = (
        f"TSDF fused {report['frames_integrated']}/{report['frames_total']} RGB-D frames "
        f"(voxel {report['settings']['voxel_size']} m) into a mesh with "
        f"{report['vertices']:,} vertices / {report['triangles']:,} triangles")
    ctx.state['_last_output'] = {k: report[k] for k in (
        'frames_total', 'frames_integrated', 'vertices', 'triangles', 'removed_fragments', 'mesh_path')}
    return ctx
