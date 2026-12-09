#!/usr/bin/env python3
"""Export the saved five-modality experiment as annotated media. No model calls."""
from __future__ import annotations
import argparse
import colorsys
import html
import itertools
import json
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omnisg.vision.pointcloud import make_views, render_view

FONT = ImageFont.load_default(size=16)
EDGES = [(i,j) for i in range(8) for j in range(i+1,8) if (i^j) in (1,2,4)]


def color(index):
    return tuple(int(255*x) for x in colorsys.hsv_to_rgb(index*.61803398875 % 1,.8,.9))


def draw_boxes(image, boxes, caption=''):
    image=image.convert('RGB').copy();draw=ImageDraw.Draw(image);occupied=[]
    for index,label,bbox in boxes:
        x,y,w,h=map(float,bbox)
        x1,y1=max(0,x),max(0,y);x2,y2=min(image.width-1,x+w),min(image.height-1,y+h)
        if x2<=x1 or y2<=y1:continue
        c=color(index);draw.rectangle((x1,y1,x2,y2),outline=c,width=3)
        text=label;tw=draw.textlength(text,font=FONT)
        tx=max(0,min(x1,image.width-tw-6));ty=max(0,y1-21)
        for offset in range(0,image.height,23):
            candidate=min(image.height-22,ty+offset)
            rect=(tx,candidate,tx+tw+6,candidate+21)
            if all(rect[2]<=r[0] or r[2]<=rect[0] or rect[3]<=r[1] or r[3]<=rect[1] for r in occupied):
                ty=candidate;break
        occupied.append((tx,ty,tx+tw+6,ty+21))
        draw.rectangle((tx,ty,tx+tw+6,ty+21),fill=c)
        draw.text((tx+3,ty+2),text,fill='white',font=FONT)
    if caption:
        out=Image.new('RGB',(image.width,image.height+30),'#171b25')
        out.paste(image,(0,30));ImageDraw.Draw(out).text((8,7),caption,fill='white',font=FONT)
        image=out
    return image


def sheet(images,path):
    width=max(im.width for im in images);height=max(im.height for im in images)
    out=Image.new('RGB',(width*2,height*((len(images)+1)//2)),'#171b25')
    for i,im in enumerate(images):out.paste(im,((i%2)*width,(i//2)*height))
    out.save(path)


def corners(node):
    box=node['grounding']['bbox3d'];yaw=box.get('rotation',[0])[0]
    c,s=np.cos(yaw),np.sin(yaw);rotation=np.array([[c,-s,0],[s,c,0],[0,0,1]])
    local=np.array(list(itertools.product([-.5,.5],repeat=3)))*box['size']
    return local@rotation.T+box['center']


def export_3d(root,output,mode):
    import plotly.graph_objects as go
    directory=root/mode;graph=json.loads((directory/'scene_graph.json').read_text())
    points=np.fromfile(directory/'3d/points.bin',dtype=np.float32).reshape(-1,3)
    colors=np.fromfile(directory/'3d/colors.bin',dtype=np.uint8).reshape(-1,3)
    indices=np.linspace(0,len(points)-1,min(25000,len(points)),dtype=int)
    p=points[indices];c=colors[indices]
    traces=[go.Scatter3d(x=p[:,0],y=p[:,1],z=p[:,2],mode='markers',name='scene',
        marker=dict(size=1.7,color=[f'rgb({r},{g},{b})' for r,g,b in c]),hoverinfo='skip')]
    for i,node in enumerate(graph['nodes']):
        verts=corners(node);xx=[];yy=[];zz=[]
        for a,b in EDGES:
            xx.extend([verts[a,0],verts[b,0],None]);yy.extend([verts[a,1],verts[b,1],None]);zz.extend([verts[a,2],verts[b,2],None])
        rgb='rgb(%d,%d,%d)'%color(i);label=f"{node['id']} {node['label']}"
        traces.append(go.Scatter3d(x=xx,y=yy,z=zz,mode='lines',line=dict(color=rgb,width=5),name=label,legendgroup=node['id'],hovertemplate=label+'<extra></extra>'))
        center=node['grounding']['bbox3d']['center']
        traces.append(go.Scatter3d(x=[center[0]],y=[center[1]],z=[center[2]],mode='text',text=[label],textfont=dict(size=12,color=rgb),legendgroup=node['id'],showlegend=False,hoverinfo='skip'))
    fig=go.Figure(traces);fig.update_layout(title=f'{mode}: predicted 3D boxes (metres, Z up)',
        legend=dict(groupclick='togglegroup'),scene=dict(aspectmode='data',xaxis_title='X (m)',yaxis_title='Y (m)',zaxis_title='Z (m)'),margin=dict(l=0,r=0,b=0,t=45))
    fig.write_html(output/f'{mode}_bbox_3d.html',include_plotlyjs=True,full_html=True)
    views=[]
    fit=np.vstack([points]+[corners(node) for node in graph['nodes']])
    for view in make_views(fit,n_ring=3,n_top=1):
        pos,target=view['pos'],view['target'];arr,_=render_view(points,colors,pos,target,width=900,height=900)
        im=Image.fromarray(arr);draw=ImageDraw.Draw(im)
        forward=(target-pos)/np.linalg.norm(target-pos);up0=np.array([0.,0.,1.])
        if abs(forward@up0)>.98:up0=np.array([0.,1.,0.])
        right=np.cross(forward,up0);right/=np.linalg.norm(right);up=np.cross(right,forward)
        for i,node in enumerate(graph['nodes']):
            verts=corners(node);rel=verts-pos;z=rel@forward
            coords=np.column_stack([450+(900/2/np.tan(np.pi/6))*(rel@right)/z,
                                    450-(900/2/np.tan(np.pi/6))*(rel@up)/z])
            for a,b in EDGES:
                if min(z[a],z[b])>0:draw.line([tuple(coords[a]),tuple(coords[b])],fill=color(i),width=3)
            if np.all(z>0):draw.text(tuple(coords.mean(axis=0)),f"{node['id']} {node['label']}",fill=color(i),font=FONT,stroke_width=1,stroke_fill='black')
        path=output/f'{mode}_bbox_{view["name"]}.png';im.save(path);views.append(im)
    sheet(views,output/f'{mode}_bbox_views.jpg')
    if mode=='rgbd':
        instances=np.fromfile(directory/'3d/instances.bin',dtype=np.uint16)
        with np.load(directory/'3d/rgbd_pixel_mapping.npz',allow_pickle=False) as data:pixels=data['pixels']
        camera=json.loads((directory/'3d/rgbd_camera.json').read_text());frames=[]
        for frame in camera['frames']:
            fi=frame['frame_index'];selected=pixels[:,0]==fi;boxes=[]
            for i,node in enumerate(graph['nodes']):
                pix=pixels[selected & (instances==i+1)]
                if len(pix)<3:continue
                ys,xs=pix[:,1],pix[:,2]
                boxes.append((i,f"{node['id']} {node['label']}",[int(xs.min()),int(ys.min()),int(xs.max()-xs.min()+1),int(ys.max()-ys.min()+1)]))
            im=Image.open(frame['color']).convert('RGB').resize((896,688))
            boxes=[(i,label,[4*v for v in box]) for i,label,box in boxes]
            im=draw_boxes(im,boxes,f'RGB-D frame {fi}: bounds of visible instance depth points')
            im.save(output/f'rgbd_bbox_frame_{fi:03d}.png');frames.append(im)
        sheet(frames,output/'rgbd_bbox_frames.jpg')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run-dir',required=True)
    ap.add_argument('--output-dir');args=ap.parse_args()
    root=Path(args.run_dir).resolve();out=Path(args.output_dir).resolve() if args.output_dir else root/'visualizations'
    if out.exists() and any(out.iterdir()):ap.error('output directory must be empty')
    out.mkdir(parents=True,exist_ok=True)
    graph=json.loads((root/'image/scene_graph.json').read_text())
    boxes=[(i,f"{n['id']} {n['label']}",n['grounding']['bbox']) for i,n in enumerate(graph['nodes']) if n.get('grounding',{}).get('bbox')]
    draw_boxes(Image.open(graph['meta']['source_file']),boxes,'Image: final predicted boxes').save(out/'image_bbox.png')
    manifest=json.loads((root/'manifest.json').read_text());text=next(j['source'] for j in manifest if j['modality']=='text')
    graph=json.loads((root/'text/scene_graph.json').read_text());segments=[]
    for i,n in enumerate(graph['nodes']):
        for span in n.get('grounding',{}).get('spans',[]):segments.append((span['start'],span['end'],i,n))
    cursor=0;chunks=[]
    image=Image.new('RGB',(1100,210),'white');draw=ImageDraw.Draw(image);font=ImageFont.load_default(size=26)
    draw.text((20,15),'Text: predicted spans',font=FONT,fill='black')
    for start,end,i,n in sorted(segments):
        chunks.append(html.escape(text[cursor:start]));rgb=color(i)
        chunks.append(f'<mark style="background:rgb{rgb};color:white" title="{html.escape(n["id"]+" "+n["label"])}">{html.escape(text[start:end])}</mark>');cursor=end
        x=20+draw.textlength(text[:start],font=font);x2=20+draw.textlength(text[:end],font=font)
        draw.rectangle((x,52,x2,88),fill=rgb)
        draw.text((20,110+i*25),f'{n["id"]}: {n["label"]} [{start}, {end})',fill=rgb,font=FONT)
    chunks.append(html.escape(text[cursor:]));draw.text((20,55),text,font=font,fill='black');image.save(out/'text_spans.png')
    (out/'text_spans.html').write_text('<!doctype html><meta charset="utf-8"><title>Text spans</title><h1>Predicted text spans</h1><p style="font:26px sans-serif">'+''.join(chunks)+'</p>')
    graph=json.loads((root/'video/scene_graph.json').read_text());cap=cv2.VideoCapture(graph['meta']['source_file'])
    fps=cap.get(cv2.CAP_PROP_FPS);width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    import imageio_ffmpeg
    encoder=imageio_ffmpeg.write_frames(str(out/'video_bbox.mp4'),(width,height+30),fps=fps,codec='libx264',pix_fmt_in='rgb24',pix_fmt_out='yuv420p',macro_block_size=1,ffmpeg_log_level='error');encoder.send(None)
    frame=0;keyframes=[];actual_frames=set(t['frame'] for n in graph['nodes'] for t in n.get('grounding',{}).get('track',[]))
    try:
        while True:
            ok,arr=cap.read()
            if not ok:break
            boxes=[];exact=[]
            for i,n in enumerate(graph['nodes']):
                track=sorted([t for t in n.get('grounding',{}).get('track',[]) if t.get('bbox')],key=lambda t:t['frame'])
                match=next((t for t in track if t['frame']==frame),None)
                label=f"{n['id']} {n['label']}"
                if match:boxes.append((i,label,match['bbox']));exact.append((i,label,match['bbox']))
                elif track and track[0]['frame']<frame<track[-1]['frame']:
                    left=max((t for t in track if t['frame']<frame),key=lambda t:t['frame']);right=min((t for t in track if t['frame']>frame),key=lambda t:t['frame'])
                    alpha=(frame-left['frame'])/(right['frame']-left['frame'])
                    box=(1-alpha)*np.array(left['bbox'])+alpha*np.array(right['bbox'])
                    boxes.append((i,label+' ~',box))
            original=Image.fromarray(cv2.cvtColor(arr,cv2.COLOR_BGR2RGB))
            im=draw_boxes(original,boxes,f'frame {frame} | ~ = interpolated between predicted keyframes')
            encoder.send(np.asarray(im))
            if frame in actual_frames:
                key=draw_boxes(original,exact,f'Predicted keyframe {frame} ({frame/fps:.2f}s)')
                key.save(out/f'video_bbox_keyframe_{frame:03d}.png');keyframes.append(key)
            frame+=1
    finally:cap.release();encoder.close()
    sheet(keyframes,out/'video_bbox_keyframes.jpg')
    for mode in ['pointcloud','rgbd']:export_3d(root,out,mode)
    links=['text_spans.html','text_spans.png','image_bbox.png','video_bbox.mp4','video_bbox_keyframes.jpg','pointcloud_bbox_3d.html','pointcloud_bbox_views.jpg','rgbd_bbox_3d.html','rgbd_bbox_views.jpg','rgbd_bbox_frames.jpg']
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Annotated modality results</title><h1>Annotated modality results</h1><ul>'+''.join(f'<li><a href="{p}">{p}</a></li>' for p in links)+'</ul><p>Video ~ boxes are interpolated for display only. RGB-D 2D boxes bound visible instance depth points; predicted 3D OBBs are shown in the 3D viewers.</p>')
    (out/'README.md').write_text('# 带定位框的结果\n\n- 图像：image_bbox.png。\n- 视频：video_bbox.mp4；真实关键帧框在video_bbox_keyframes.jpg。非关键帧的框采用线性插值并标记~，只用于可视化，没有重新预测。\n- 点云：pointcloud_bbox_3d.html（离线可旋转、缩放）及pointcloud_bbox_views.jpg（真实三维OBB的投影）。\n- RGB-D：rgbd_bbox_3d.html及rgbd_bbox_views.jpg；rgbd_bbox_frames.jpg是各实例可见深度点的二维范围，不是新的VLM二维定位。\n- 文本：text_spans.html / text_spans.png，用字符区间高亮表示定位。\n\nindex.html 为全部结果的查看入口。\n')
    print(json.dumps({'output':str(out),'video_frames':frame,'actual_keyframes':len(keyframes),'files':links},indent=2))


if __name__=='__main__':main()
