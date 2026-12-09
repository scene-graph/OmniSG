"""Summarize a saved video job, including dense-frame coverage and API usage."""
import argparse,json
from pathlib import Path
from omnisg.core.schema import SceneGraph

ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run-dir',required=True);ap.add_argument('--prior-calls-dir');args=ap.parse_args()
r=Path(args.run_dir).resolve();d=r/'video';g=SceneGraph.model_validate_json((d/'scene_graph.json').read_text());a=json.loads((d/'video/association.json').read_text());row=json.loads((r/'summary.json').read_text())[0]
ids={n.id for n in g.nodes};assert all(e.subject in ids and e.object in ids for e in g.edges)
counts=json.loads((d/'visualizations/frame_box_counts.json').read_text())
prior=[json.loads(p.read_text()) for p in Path(args.prior_calls_dir).glob('call_*.json')] if args.prior_calls_dir else []
prior_tokens=sum((x.get('usage') or {}).get('total_tokens',0) for x in prior)
record=dict(result=row,mode=a['mode'],warnings=a.get('warnings',[]),cached_frame_predictions=True,
 total_api_calls=len(prior)+row['api_calls'],total_tokens=prior_tokens+row['token_usage']['total_tokens'],
 frames_with_boxes=sum(c['direct_track_boxes']>0 for c in counts),total_decoded_frames=len(counts),
 middle_frame_boxes=next((c for c in counts if c['frame']==25),None),
 nodes=[dict(id=n.id,track_id=n.track_id,label=n.label,track_frames=len(n.grounding.track),mask_frames=sum(bool(t.mask_rle) for t in n.grounding.track)) for n in g.nodes])
(r/'dense_report.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
lines=['# 视频 node-first + SAM2 GPU 试跑','',f"模式：{a['mode']}；4个关键帧，SAM2传播步长1。",'',
 f"最终节点：{len(g.nodes)}；时序关系：{len(g.edges)}；本轮耗时：{row['elapsed_seconds']:.1f}秒。",
 f"本轮新增API调用：{row['api_calls']}；包括此前补充关键帧的57次请求，共{record['total_api_calls']}次、{record['total_tokens']} token。",
 f"解码帧数：{len(counts)}；有直接轨迹框的帧数：{record['frames_with_boxes']}；第25帧：{record['middle_frame_boxes']}。",'',
 '视频：`video/visualizations/video_bbox.mp4`；关键帧：`video/visualizations/keyframes_track_bbox.jpg`。',
 '逐帧框数：`video/visualizations/frame_box_counts.json`；关联得分：`video/video/association.json`。','',
 '本次使用真实SAM2传播；未使用身份GT评估跟踪准确率，未实现动态触发node-first。','',
 '| 轨迹 | 类别 | 定位帧数 | mask帧数 |','|---|---|---:|---:|']
for n in record['nodes']:lines.append(f"| {n['track_id']} | {n['label']} | {n['track_frames']} | {n['mask_frames']} |")
(r/'REPORT.md').write_text('\n'.join(lines))
print(json.dumps({k:v for k,v in record.items() if k!='nodes'},ensure_ascii=False))
