"""Visibility-aware cameras used only by 3D relationship prediction."""
from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np


def ray_scene(vertices, faces):
    import open3d as o3d
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh(
        o3d.core.Tensor(np.asarray(vertices, np.float32)),
        o3d.core.Tensor(np.asarray(faces, np.uint32))))
    # Build the acceleration structure now, so concurrent pair threads only read it.
    scene.cast_rays(o3d.core.Tensor(np.zeros((1, 6), np.float32)))
    return scene


def rays_for_pose(pose, width, height, fov):
    import open3d as o3d
    from .pointcloud import _camera_axes
    _, _, up = _camera_axes(np.asarray(pose['pos']), np.asarray(pose['target']))
    return o3d.t.geometry.RaycastingScene.create_rays_pinhole(
        fov_deg=float(fov), center=np.asarray(pose['target'], np.float32),
        eye=np.asarray(pose['pos'], np.float32), up=-np.asarray(up, np.float32),
        width_px=width, height_px=height)


def generate_candidates(a, b, cfg):
    joint = np.concatenate([a, b])
    lo, hi = joint.min(0), joint.max(0)
    target = (lo + hi) / 2
    radius = max(np.linalg.norm(hi - lo) / 2, .1)
    step = float(cfg.get('azimuth_step_deg', 30))
    if not 0 < step <= 360:
        raise ValueError('azimuth_step_deg must be in (0,360]')
    # distance_mode "scale" (default, original): camera distance = radius * scale.
    # distance_mode "fit": distance = the distance at which the pair's bounding sphere
    # just fills the field of view, times each of fit_scales (camera distance follows
    # the FOV, so large pairs are not pushed far outside the room and small pairs are
    # not rendered tiny).
    mode = str(cfg.get('distance_mode', 'scale'))
    if mode == 'scale':
        distances = [radius * float(s) for s in cfg.get('distance_scales', [1.5, 2.5])]
    elif mode == 'fit':
        fit = radius / np.sin(np.deg2rad(float(cfg.get('fov_deg', 60))) / 2)
        distances = [fit * float(s) for s in cfg.get('fit_scales', [1.05, 1.5])]
    else:
        raise ValueError('distance_mode must be scale or fit')
    poses = []
    for dist in distances:
        if not np.isfinite(dist) or dist <= 0:
            raise ValueError('camera distances must be positive and finite')
        for el in cfg.get('elevation_angles_deg', [15, 30, 45]):
            for az in np.arange(0, 360, step):
                e, t = np.deg2rad([el, az])
                pos = target + dist * np.array([np.cos(e)*np.cos(t), np.cos(e)*np.sin(t), np.sin(e)])
                poses.append({'name': f'candidate_{len(poses):03d}', 'pos': pos, 'target': target.copy()})
    limit = int(cfg.get('num_candidates', 72))
    if limit < 1:
        raise ValueError('num_candidates must be positive')
    if len(poses) > limit:
        poses = [poses[i] for i in np.linspace(0, len(poses)-1, limit, dtype=int)]
    return poses


def frustum_coverage(points, pose, width, height, fov):
    from .pointcloud import _camera_axes
    forward, right, up = _camera_axes(np.asarray(pose['pos']), np.asarray(pose['target']))
    rel = points - pose['pos']
    z = rel @ forward
    focal = width / (2 * np.tan(np.deg2rad(fov)/2))
    x = width/2 + focal * (rel @ right) / np.maximum(z, 1e-8)
    y = height/2 - focal * (rel @ up) / np.maximum(z, 1e-8)
    return float(np.mean((z > 1e-4) & (x >= 0) & (x < width) & (y >= 0) & (y < height)))


def free_space_reason(pos, scene, bounds, solids, clearance):
    import open3d as o3d
    if np.any(pos < bounds[0]) or np.any(pos > bounds[1]):
        return 'outside_scene_bounds'
    query = o3d.core.Tensor(np.asarray([pos], np.float32))
    if float(scene.compute_distance(query).numpy()[0]) < clearance:
        return 'insufficient_clearance'
    for solid in solids:
        if float(solid.compute_occupancy(query, nsamples=3).numpy()[0]) > .5:
            return 'inside_closed_geometry'
    return None


def mask_metrics(visible, references, cfg):
    pixels = [int(m.sum()) for m in visible]
    refs = [int(m.sum()) for m in references]
    if not all(refs):
        return None, 'empty_reference_mask'
    if min(refs) < int(cfg.get('min_projected_pixels', 400)):
        return None, 'small_projected_object'
    visibility = [min(1., p/r) for p,r in zip(pixels,refs)]
    if min(visibility) < float(cfg.get('min_visibility', .6)):
        return None, 'insufficient_visibility'
    if min(pixels) < int(cfg.get('min_projected_pixels', 400)):
        return None, 'small_visible_object'
    h,w = visible[0].shape
    yy,xx = np.nonzero(visible[0] | visible[1])
    center = np.array([(xx.min()+xx.max())/2, (yy.min()+yy.max())/2])
    centering = float(np.clip(1-np.linalg.norm((center-[w/2,h/2])/[w/2,h/2])/np.sqrt(2),0,1))
    area = float(np.clip(min(pixels)/(w*h*float(cfg.get('target_area_ratio', .05))),0,1))
    weights = np.array([cfg.get('weights',{}).get(k,d) for k,d in [('visibility',.5),('area',.3),('centering',.2)]],float)
    if not np.isfinite(weights).all() or min(weights)<0 or weights.sum()<=0:
        raise ValueError('view weights must be finite, nonnegative, with positive sum')
    components = [min(visibility),area,centering]
    return {'visible_pixels':pixels,'reference_pixels':refs,'visibility':visibility,
            'occlusion_ratio':[1-v for v in visibility], 'visibility_score':components[0],
            'area_score':area,'centering_score':centering,
            'score':float(np.dot(weights/weights.sum(),components))}, None


def diverse_top_k(rows, cfg):
    selected=[]
    for row in sorted(rows,key=lambda r:(-r['score'],r['name'])):
        direction=np.asarray(row['pos'])-row['target']; direction=direction/np.linalg.norm(direction)
        if all(np.rad2deg(np.arccos(np.clip(np.dot(direction, (np.asarray(s['pos'])-s['target'])/np.linalg.norm(np.asarray(s['pos'])-s['target'])),-1,1))) >= float(cfg.get('min_angular_separation_deg',20)) for s in selected):
            selected.append(row)
        if len(selected)>=int(cfg.get('top_k',3)):
            break
    return selected


class PairViewSelector:
    def __init__(self, vertices, faces, cfg):
        import open3d as o3d
        self.vertices=np.asarray(vertices); self.faces=np.asarray(faces); self.cfg=cfg
        self.scene=ray_scene(vertices,faces)
        self.bounds=(self.vertices.min(0),self.vertices.max(0))
        # Occupancy of a room shell is ambiguous. Only small closed components
        # are treated as solids; open geometry uses clearance and bounds checks.
        mesh=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),o3d.utility.Vector3iVector(faces))
        labels,counts,_=mesh.cluster_connected_triangles()
        labels=np.asarray(labels); self.solids=[]
        scene_volume=float(np.prod(self.bounds[1]-self.bounds[0]))
        for label,count in enumerate(counts):
            if count<4: continue
            part=o3d.geometry.TriangleMesh(mesh)
            part.remove_triangles_by_mask(labels!=label); part.remove_unreferenced_vertices()
            if part.is_watertight() and np.prod(part.get_axis_aligned_bounding_box().get_extent()) < .25*scene_volume:
                self.solids.append(ray_scene(np.asarray(part.vertices),np.asarray(part.triangles)))

    def select(self, a_idx, b_idx):
        cfg=self.cfg; w=int(cfg.get('width',768)); h=int(cfg.get('height',768)); fov=float(cfg.get('fov_deg',60))
        if w<1 or h<1 or not 0<fov<179 or int(cfg.get('top_k',3))<1:
            raise ValueError('invalid camera resolution, FOV or top_k')
        a=self.vertices[a_idx]; b=self.vertices[b_idx]
        if not len(a) or not len(b) or not np.isfinite(np.concatenate([a,b])).all():
            return [],{'candidates':[],'limitation':'empty_or_invalid_target_geometry'}
        refs=[]
        for idx in (a_idx,b_idx):
            membership=np.zeros(len(self.vertices),bool); membership[idx]=True
            faces=self.faces[membership[self.faces].sum(axis=1)>=2]
            if not len(faces):
                return [],{'candidates':[],'limitation':'target_has_no_triangle_surface'}
            refs.append(ray_scene(self.vertices,faces))
        rows=[]; valid=[]
        for pose in generate_candidates(a,b,cfg):
            row={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in pose.items()}
            clearance=float(cfg.get('min_clearance_m',.15))
            reason=free_space_reason(pose['pos'],self.scene,self.bounds,self.solids,clearance)
            if reason in ('outside_scene_bounds','insufficient_clearance') and cfg.get('pull_inside',False):
                # Slide the camera along its ray towards the target until it is in free
                # space inside the scene (stops before getting closer than min_pull_distance_m).
                target=np.asarray(pose['target']); start=np.asarray(pose['pos'])
                full=float(np.linalg.norm(start-target)); floor=float(cfg.get('min_pull_distance_m',.6))
                for frac in np.linspace(.9,.1,9):
                    pos=target+(start-target)*frac
                    if full*frac<floor: break
                    if free_space_reason(pos,self.scene,self.bounds,self.solids,clearance) is None:
                        pose={**pose,'pos':pos}; row['pos']=pos.tolist(); row['pulled_inside']=round(float(frac),2)
                        reason=None; break
            if not reason:
                coverage=[frustum_coverage(p,pose,w,h,fov) for p in (a,b)]
                row['frustum_coverage']=coverage
                # min_frustum_coverage_larger (default = min_frustum_coverage) applies to the
                # object with the larger bounding box, so a small object can be framed next to
                # a room-sized one (wall, floor, rug) that cannot fit in the image.
                need=float(cfg.get('min_frustum_coverage',.8))
                need_large=float(cfg.get('min_frustum_coverage_larger',need))
                larger=int(np.ptp(b,axis=0).prod()>np.ptp(a,axis=0).prod())
                required=[need_large if k==larger else need for k in (0,1)]
                if any(c<r for c,r in zip(coverage,required)): reason='frustum_clipping'
            if not reason:
                rays=rays_for_pose(pose,w,h,fov)
                full=self.scene.cast_rays(rays)['t_hit'].numpy()
                depths=[s.cast_rays(rays)['t_hit'].numpy() for s in refs]
                reference=[np.isfinite(d) for d in depths]
                visible=[m & np.isclose(d,full,rtol=1e-4,atol=1e-3) for d,m in zip(depths,reference)]
                metrics,reason=mask_metrics(visible,reference,cfg)
                if metrics: row.update(metrics)
            row['rejection_reason']=reason
            rows.append(row)
            if not reason: valid.append(row)
        chosen=diverse_top_k(valid,cfg)
        return chosen,{'candidates':rows,'selected':chosen,'valid_count':len(valid),
            'limitation': ('fewer_than_top_k_valid_diverse_views' if len(chosen)<int(cfg.get('top_k',3)) else None),
            'free_space_note':'Conservative bounds + surface clearance + small watertight component occupancy; room interiors/open meshes have no exact free-space guarantee.'}


def prepare_relationship_views(ctx):
    """Build the per-scene selector (and textured render data) once; safe to call again.

    Call this before rendering pairs from several threads, so the threads share it."""
    from .textured_renderer import find_textured_obj, load_textured_mesh, prepare_textured_scene
    cfg=(ctx.config.get('pointcloud') or {}).get('relationship_view_selection') or {}
    data=ctx.state['pc']
    key='_relationship_view_selector'
    if key not in ctx.state:
        # Same renderer rule as pc_render_views: UV-textured mesh when available, else a
        # plain triangle mesh (vertex colours). The selector itself only needs geometry.
        renderer=str((ctx.config.get('pointcloud') or {}).get('renderer','auto')).lower()
        if renderer not in {'auto','legacy','textured_uv'}:
            raise ValueError('pointcloud.renderer must be auto, legacy, or textured_uv')
        mesh=None
        if renderer in {'auto','textured_uv'}:
            path=find_textured_obj(ctx.source_file)
            if path is not None:
                mesh=load_textured_mesh(str(path))
                if len(data['points'])<len(mesh.vertices) or not np.allclose(data['points'][:len(mesh.vertices)],mesh.vertices,atol=.01):
                    raise ValueError('PLY/OBJ vertex correspondence unavailable')
            elif renderer=='textured_uv':
                raise ValueError('visibility_aware with pointcloud.renderer=textured_uv requires a UV-textured mesh')
        if mesh is not None:
            selector=PairViewSelector(data['points'],data['faces'],cfg)
        else:
            if data.get('faces') is None:
                raise ValueError('visibility_aware requires triangle faces (UV-textured mesh or a plain mesh '
                                 'whose faces were kept; raise pointcloud.max_points above the vertex count)')
            selector=PairViewSelector(data['points'][:data.get('n_base',len(data['points']))],data['faces'],cfg)
        prepared=prepare_textured_scene(mesh,data['faces']) if mesh is not None else None
        ctx.state[key]=(mesh,selector,prepared)
    ctx.state.setdefault('relationship_view_reports',{})
    return ctx.state[key]


def relationship_pair_image(ctx, a, b):
    """Return one montage path to preserve the VLM's single-image interface."""
    import copy
    from PIL import Image
    from .textured_renderer import render_textured_mesh_view
    from .pointcloud import render_mesh_view
    from ..operators.pc_graph import _pair_crop
    cfg=(ctx.config.get('pointcloud') or {}).get('relationship_view_selection') or {}
    data=ctx.state['pc']; instances=ctx.state['instances']
    root=Path(ctx.state['pc_dir'])/'relationship_views'/f'pair_{a}_{b}'
    root.mkdir(parents=True,exist_ok=True)
    mesh,selector,prepared=prepare_relationship_views(ctx)
    poses,report=selector.select(instances[a]['point_idx'],instances[b]['point_idx'])
    if cfg.get('debug',False):
        (root/'summary.json').write_text(json.dumps(report,indent=2))
    ctx.state['relationship_view_reports'][f'{a}_{b}']=report
    if not poses: return None
    panels=[]
    for rank,p in enumerate(poses):
        if mesh is not None:
            rgb,idx,_,_=render_textured_mesh_view(mesh,data['faces'],np.array(p['pos']),np.array(p['target']),
                width=int(cfg.get('width',768)),height=int(cfg.get('height',768)),fov_deg=float(cfg.get('fov_deg',60)),
                prepared=prepared)
        else:
            rgb,idx=render_mesh_view(data['points'],data['colors'],data['faces'],np.array(p['pos']),np.array(p['target']),
                width=int(cfg.get('width',768)),height=int(cfg.get('height',768)),fov_deg=float(cfg.get('fov_deg',60)))
        directory=root/f'view_{rank}'; directory.mkdir(exist_ok=True)
        path=directory/'rgb.png'; Image.fromarray(rgb).save(path)
        child=copy.copy(ctx); child.state=dict(ctx.state); child.config=copy.deepcopy(ctx.config)
        child.config.setdefault('pointcloud',{})['relationship_view_selection']={'method':'original'}
        child.state['views']=[{'path':str(path),'index_map':idx}]; child.state['pc_dir']=str(directory)
        annotated=_pair_crop(child,a,b)
        if annotated:
            with Image.open(annotated) as im: panels.append(im.convert('RGB'))
    if not panels: return None
    canvas=Image.new('RGB',(sum(p.width for p in panels),max(p.height for p in panels)),'white')
    x=0
    for panel in panels: canvas.paste(panel,(x,0)); x+=panel.width
    path=root/'selected_views.jpg'; canvas.save(path,quality=95)
    return str(path)
