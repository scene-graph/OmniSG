"""Compare four-view geometry/rendering only; never load annotation fields."""
import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import numpy as np
from PIL import Image, ImageDraw
from omnisg.vision.textured_renderer import load_textured_mesh, render_textured_mesh_view
from omnisg.vision.pointcloud import strip_ceiling_faces, make_views, _camera_axes
from omnisg.vision.global_discovery_views import _scene, visible_surface, GeometrySpace, surface_quality
from omnisg.operators.pc_ingest import pc_render_views


def quality(samples, indices, pose, width=768, fov=60):
    # Shared formula: diagnostic for V1, actual objective for V2.
    return surface_quality(samples, indices, pose, width, fov)['quality']


def main():
    p=argparse.ArgumentParser();p.add_argument('--mesh',required=True);p.add_argument('--output',required=True);p.add_argument('--include-v2',action='store_true')
    args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    mesh=load_textured_mesh(args.mesh);faces=strip_ceiling_faces(mesh.vertices,mesh.triangles)
    config={'method':'visibility_aware','top_k':4,'grid_spacing_m':.5,'camera_heights_m':[1.2,1.6],
        'min_surface_clearance_m':.15,'azimuth_step_deg':45,'elevation_angles_deg':[-20,0,20],
        'max_candidates':1000,'surface_samples':50000,'random_seed':42,'debug':True}
    ctx=SimpleNamespace(source_file=args.mesh,config={'pointcloud':{'pipeline_mode':'node_first','renderer':'textured_uv',
        'render_size':768,'save_render_maps':True,'artifact_dir':str(out/'v1'),
        'global_discovery_view_selection':config}},state={'pc':{'points':mesh.vertices,'faces':mesh.triangles},'pc_dir':str(out/'v1')})
    Path(ctx.state['pc_dir']).mkdir(exist_ok=True)
    pc_render_views(ctx)
    report=ctx.state['global_discovery_view_report']
    poses=json.load(open(out/'v1/camera_poses.json'))['views']
    v1=[{'name':r['name'],'pos':np.array(r['position']),'target':np.array(r['target'])} for r in poses]
    v2=[];report_v2=None
    if args.include_v2:
        ctx.config['pointcloud']['global_discovery_view_selection']={**config,'method':'quality_aware',
            'quality':{'min_pixels_per_square_meter':1000,'target_pixels_per_square_meter':10000,'normal_mode':'two_sided'}}
        ctx.state['pc_dir']=str(out/'v2');Path(ctx.state['pc_dir']).mkdir(exist_ok=True)
        pc_render_views(ctx)
        report_v2=ctx.state['global_discovery_view_report']
        poses_v2=json.load(open(out/'v2/camera_poses.json'))['views']
        v2=[{'name':r['name'],'pos':np.array(r['position']),'target':np.array(r['target'])} for r in poses_v2]
        assert [p['position'] for p in report['positions'] if p['valid']]==[p['position'] for p in report_v2['positions'] if p['valid']]
        assert [(p['pos'],p['target']) for p in report['candidates']]==[(p['pos'],p['target']) for p in report_v2['candidates']]

    z=np.load(out/'v1/global_discovery_views/surface_samples.npz')
    samples={k:z[k] for k in z.files}
    v=mesh.vertices; center=(v.min(0)+v.max(0))/2; distance=.9*np.linalg.norm(v.max(0)-v.min(0))
    baseline=[]
    for i in range(4):
        az=2*np.pi*i/4;el=np.deg2rad(58)
        baseline.append({'name':f'baseline_{i}','pos':center+distance*np.array([np.cos(az)*np.cos(el),np.sin(az)*np.cos(el),np.sin(el)]),'target':center})
    current=make_views(v,n_ring=4,n_top=0,elevation_deg=58)
    space=GeometrySpace(mesh.vertices,mesh.triangles,config)
    scene=_scene(v,faces);metrics={};images={}
    groups=[('baseline',baseline),('current03',current),('v1',v1)]+([('v2',v2)] if args.include_v2 else [])
    for method,views in groups:
        folder=out/method;folder.mkdir(exist_ok=True)
        union=set();best=np.zeros(len(samples['points']));fractions=[];qualities=[];paths=[];pose_rows=[]
        for i,pose in enumerate(views):
            rgb,idx,depth,face=render_textured_mesh_view(mesh,faces,pose['pos'],pose['target'],width=768,height=768)
            path=folder/f'selected_{i:02d}.png';Image.fromarray(rgb).save(path);paths.append(path)
            np.savez_compressed(folder/f'selected_{i:02d}_maps.npz',point_index=idx,depth=depth,face_id=face)
            visible=visible_surface(scene,samples,pose)
            union.update(visible.tolist());fractions.append(len(visible)/len(best))
            q=quality(samples,visible,pose);best[visible]=np.maximum(best[visible],q)
            qualities.extend(q.tolist())
            pose_rows.append({'name':pose['name'],'pos':pose['pos'].tolist(),'target':pose['target'].tolist()})
        (folder/'poses.json').write_text(json.dumps(pose_rows,indent=2))
        metrics[method]={'images':len(views),'surface_coverage':len(union)/len(best),
            'geometry_checks':[space.check(p['pos']) for p in views],
            'quality_weighted_coverage_diagnostic':float(best.mean()),
            'mean_quality_on_visible_observations_diagnostic':float(np.mean(qualities)) if qualities else 0,
            'mean_single_view_surface_coverage':float(np.mean(fractions)) if fractions else 0}
        images[method]=paths
    sheet=Image.new('RGB',(768*len(groups),800*4),'white');draw=ImageDraw.Draw(sheet)
    for col,(method,_) in enumerate(groups):
        for row,path in enumerate(images[method]):
            sheet.paste(Image.open(path),(col*768,row*800+32))
            draw.text((col*768+10,row*800+8),f'{method} | view {row}',fill='black')
    sheet.save(out/'comparison.jpg',quality=94)
    summary={'input_mesh':args.mesh,'gt_used':False,'vlm_calls':0,'sam3_calls':0,
             'resolution':[768,768],'fov_deg':60,'metrics':metrics,
             'v1_summary':{k:v for k,v in report.items() if k not in ('positions','candidates','selected')},
             'note':'V1 optimizes area coverage; V2 (if enabled) optimizes best per-surface quality. Coverage metrics are not object recall.'}
    if report_v2 is not None:
        summary['v2_summary']={k:v for k,v in report_v2.items() if k not in ('positions','candidates','selected')}
        assert len(v2)==4,'V2 did not find four views'
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)
    assert len(v1)==4,'V1 did not find four views'
if __name__=='__main__':main()
