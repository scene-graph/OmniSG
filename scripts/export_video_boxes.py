#!/usr/bin/env python3
"""Export saved video tracks and keyframe detections as annotated H.264 media."""
import argparse
import json
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import imageio_ffmpeg
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.export_multimodal_boxes import draw_boxes, sheet


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-dir',required=True,help='directory containing scene_graph.json and video/')
    ap.add_argument('--output-dir')
    args=ap.parse_args();directory=Path(args.run_dir).resolve()
    graph=json.loads((directory/'scene_graph.json').read_text())
    frames=json.loads((directory/'video/frame_graphs.json').read_text())
    assoc=json.loads((directory/'video/association.json').read_text())
    out=Path(args.output_dir).resolve() if args.output_dir else directory/'visualizations'
    if out.exists() and any(out.iterdir()):ap.error('output directory must be empty')
    out.mkdir(parents=True,exist_ok=True)
    cap=cv2.VideoCapture(graph['meta']['source_file'])
    fps=cap.get(cv2.CAP_PROP_FPS);width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    keyframes={f['kf']['frame'] for f in frames};images=[];fi=0;counts=[]
    track_maps=[{t['frame']:t for t in n.get('grounding',{}).get('track',[]) if t.get('bbox')} for n in graph['nodes']]
    encoder=imageio_ffmpeg.write_frames(str(out/'video_bbox.mp4'),(width,height+30),fps=fps,
        codec='libx264',pix_fmt_in='rgb24',pix_fmt_out='yuv420p',macro_block_size=1,ffmpeg_log_level='error')
    encoder.send(None)
    try:
        while True:
            ok,arr=cap.read()
            if not ok:break
            boxes=[];direct=0
            for i,(node,regions) in enumerate(zip(graph['nodes'],track_maps)):
                track=sorted(regions.values(),key=lambda r:r['frame'])
                tid=node.get('track_id') or node['id'];label=f"T{int(tid.split('_')[-1])} {node['label']}" if tid.startswith('track_') else f"{tid} {node['label']}"
                hit=regions.get(fi)
                if hit:boxes.append((i,label,hit['bbox']));direct+=1
                elif track and track[0]['frame']<fi<track[-1]['frame']:
                    left=max((t for t in track if t['frame']<fi),key=lambda t:t['frame'])
                    right=min((t for t in track if t['frame']>fi),key=lambda t:t['frame'])
                    a=(fi-left['frame'])/(right['frame']-left['frame'])
                    boxes.append((i,label+' ~',(1-a)*np.array(left['bbox'])+a*np.array(right['bbox'])))
            caption=f"frame {fi} | {assoc['mode']} {assoc['config']['method']} | ~ = display interpolation"
            im=draw_boxes(Image.fromarray(cv2.cvtColor(arr,cv2.COLOR_BGR2RGB)),boxes,caption)
            encoder.send(np.asarray(im));counts.append(dict(frame=fi,direct_track_boxes=direct,display_boxes=len(boxes)))
            if fi in keyframes:
                im.save(out/f'keyframe_{fi:06d}_track_bbox.png');images.append(im)
            if fi in (0,12,25,38,50):im.save(out/f'preview_{fi:06d}.png')
            fi+=1
    finally:cap.release();encoder.close()
    sheet(images,out/'keyframes_track_bbox.jpg')
    local=[]
    for f in frames:
        boxes=[(i,f"{n['name']} {n['label']}",n['box']) for i,n in enumerate(f['entities'])]
        im=draw_boxes(Image.open(f['kf']['path']),boxes,f"frame {f['kf']['frame']}: node-first detections")
        im.save(out/f"keyframe_{f['kf']['frame']:06d}_local_bbox.png");local.append(im)
    sheet(local,out/'keyframes_local_bbox.jpg')
    (out/'frame_box_counts.json').write_text(json.dumps(counts,indent=2))
    (out/'track_labels.json').write_text(json.dumps([dict(display=f"T{int(n['track_id'].split('_')[-1])}",track_id=n['track_id'],label=n['label']) for n in graph['nodes']],indent=2))
    cap=cv2.VideoCapture(str(out/'video_bbox.mp4'));decoded=0
    while cap.read()[0]:decoded+=1
    cap.release();assert decoded==fi
    (out/'validation.json').write_text(json.dumps(dict(source_decoded_frames=fi,output_decoded_frames=decoded,keyframes=sorted(keyframes),association_mode=assoc['mode']),indent=2))
    (out/'README.md').write_text('T数字对应track_labels.json中的统一轨迹ID。\n直接框来自保存的轨迹；~仅表示缺帧时的显示插值。\nkeyframes_track_bbox.jpg显示轨迹，keyframes_local_bbox.jpg显示关键帧node-first原始检测。\n')
    print(json.dumps(dict(output=str(out),frames=fi,mode=assoc['mode']),indent=2))


if __name__=='__main__':main()
