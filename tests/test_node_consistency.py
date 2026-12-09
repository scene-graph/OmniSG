"""Unit tests use synthetic predictions, never GT or a remote model."""
import json
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from omnisg.eval.node_consistency.metrics import aggregate_scores,summarize,scan_thresholds
from omnisg.eval.node_consistency.io import read_scenes,digest
from omnisg.eval.node_consistency.images import target_crop,ViewBuilder
from omnisg.eval.node_consistency.runner import prepare,score_prepared
from omnisg.vision.rle import encode_mask


def graph_file(root,modality,nodes,source='missing'):
    path=root/'scene_graph.json';root.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps({'meta':{'modality':modality,'source_file':str(source)},'nodes':nodes,'edges':[]}))
    return path


def test_aggregation_and_threshold_boundaries():
    r=aggregate_scores([.1,.4,.9],threshold=.4)
    assert r['mean_similarity']==pytest.approx(1.4/3)
    assert r['median_similarity']==.4 and r['max_similarity']==.9
    assert r['evaluation_status']=='consistent'
    assert aggregate_scores([.4],threshold=.4)['evaluation_status']=='consistent'
    assert aggregate_scores([.4],threshold=.5)['evaluation_status']=='inconsistent'
    assert aggregate_scores([.4])['evaluation_status']=='scored'
    assert aggregate_scores([])['evaluation_status']=='missing_image'
    assert aggregate_scores([.1,.9],aggregation='max')['aggregated_similarity']==.9
    with pytest.raises(ValueError):aggregate_scores([float('nan')])


def test_micro_macro_missing_and_no_threshold():
    def row(scene,value):return {'scene_id':scene,'modality':'image',**aggregate_scores([] if value is None else [value],threshold=.5)}
    rows=[row('a',.9),row('a',.8),row('b',.1),row('c',None)]
    scenes=[{'scene_id':i,'modality':'image'} for i in ['a','b','c']]
    sr,s=summarize(rows,scenes,.5)
    assert s['micro_average_consistency_rate']==pytest.approx(2/3)
    assert s['macro_average_consistency_rate']==.5
    assert s['image_coverage']==.75 and sr[2]['consistency_rate'] is None
    assert summarize([dict(r,threshold_used=None) for r in rows],scenes,None)[1]['consistency_rate'] is None
    assert scan_thresholds(rows,scenes)[0]['threshold_used']==-1


def test_crop_mask_and_aspect_ratio():
    image=Image.new('RGB',(80,40),(10,20,30))
    cropped,meta=target_crop(image,[10,10,20,10],margin=0)
    assert meta['unpadded_size']==[20,10] and cropped.size==(20,20)
    assert np.asarray(cropped)[0,0].tolist()==[128,128,128]
    mask=np.zeros((40,80),bool);mask[10:20,10:30]=True
    cropped,meta=target_crop(image,mask=mask,margin=.2)
    assert meta['visible_pixels']==200
    with pytest.raises(ValueError):target_crop(image,[100,100,3,3])
    with pytest.raises(ValueError):target_crop(image,mask=np.zeros((40,80),bool))


def test_image_and_missing_source(tmp_path):
    image=tmp_path/'source_oriented.png';Image.new('RGB',(100,50),'red').save(image)
    p=graph_file(tmp_path,'image',[{'id':'arbitrary_id','label':'chair','grounding':{'bbox':[10,10,20,10]}}])
    scene=read_scenes(p)[0];builder=ViewBuilder(scene,tmp_path/'crops')
    views,errors=builder.build(scene['graph']['nodes'][0])
    assert len(views)==1 and not errors
    assert views[0]['source_image_path']==str(image)
    assert Image.open(views[0]['image_path']).width==Image.open(views[0]['image_path']).height
    builder.close();image.unlink()
    builder=ViewBuilder(scene,tmp_path/'missing')
    assert builder.build(scene['graph']['nodes'][0])[0]==[]


def test_video_uses_frame_number_not_keyframe_ordinal(tmp_path):
    key=tmp_path/'kf_01.jpg';Image.new('RGB',(40,30),'blue').save(key)
    mask=np.zeros((30,40),bool);mask[4:14,5:20]=True
    (tmp_path/'frame_graphs.json').write_text(json.dumps([{'kf':{'index':1,'frame':13,'path':str(key)}}]))
    node={'id':'track_node','label':'dog','grounding':{'track':[{'frame':13,'bbox':[5,4,15,10],'mask_rle':encode_mask(mask)}]}}
    p=graph_file(tmp_path,'video',[node])
    builder=ViewBuilder(read_scenes(p)[0],tmp_path/'crops')
    views,_=builder.build(node)
    assert len(views)==1 and views[0]['frame']==13
    assert views[0]['visible_pixels']==150
    builder.close()


def test_pointcloud_uses_final_points_not_whole_source_mask(tmp_path):
    art=tmp_path/'3d';folder=art/'node_first';folder.mkdir(parents=True)
    image=art/'view_test.png';Image.new('RGB',(12,12),'green').save(image)
    mapping=np.full((12,12),2);mapping[2:6,2:6]=0;mapping[6:10,2:6]=1
    np.savez(art/'view_test_render_maps.npz',point_index=mapping)
    np.savez(art/'instances.npz',arbitrary_node=np.array([0,1]))
    np.savez(folder/'final_instances.npz',instance_0000=np.array([0,1]))
    (folder/'final_instances.json').write_text(json.dumps({'instances':[{'observations':['obs'] }]}))
    (folder/'backprojected_candidates.json').write_text(json.dumps({'candidates':[{'candidate_id':'obs','view':'test','view_path':str(image)}]}))
    node={'id':'arbitrary_node','label':'chair','grounding':{'point_indices_uri':'3d/instances.npz','bbox3d':{}}}
    p=graph_file(tmp_path,'pointcloud',[node])
    builder=ViewBuilder(read_scenes(p)[0],tmp_path/'crops')
    views,_=builder.build(node)
    assert len(views)==1 and views[0]['visible_pixels']==32
    assert views[0]['preprocessing_policy']=='final_instance_index_map'
    builder.close()


def test_existing_node_crops_preferred(tmp_path):
    art=tmp_path/'3d';art.mkdir();Image.new('RGB',(30,10),'red').save(art/'crop_i2_v0.jpg')
    node={'id':'n2','label':'lamp','grounding':{}}
    p=graph_file(tmp_path,'pointcloud',[node]);builder=ViewBuilder(read_scenes(p)[0],tmp_path/'crops')
    views,_=builder.build(node)
    assert len(views)==1 and views[0]['preprocessing_policy']=='existing_node_crop'


def test_duplicate_ids_and_gt_input_rejected(tmp_path):
    p=graph_file(tmp_path,'image',[{'id':'n0','label':'a'},{'id':'n0','label':'b'}])
    with pytest.raises(ValueError,match='duplicate'):read_scenes(p)
    gt=tmp_path/'gt_scene_graph.json';p.rename(gt)
    with pytest.raises(ValueError,match='GT'):read_scenes(gt)


class FakeEncoder:
    def score(self,paths,texts):return [{'cosine_similarity':.6} for p in paths]
    def runtime_report(self):return {'model':'fake_unit_fixture','revision':'test','model_load_count':1}


def test_end_to_end_reports_and_input_immutability(tmp_path):
    source=tmp_path/'input';source.mkdir()
    Image.new('RGB',(30,20),'red').save(source/'source_oriented.png')
    p=graph_file(source,'image',[{'id':'n0','label':'<script>chair</script>','grounding':{'bbox':[0,0,10,10]}},
        {'id':'n1','label':'table','grounding':{}}])
    before=digest(p);out=tmp_path/'output';out.mkdir()
    payload=prepare(p,out)
    loads=[]
    def factory():loads.append(1);return FakeEncoder()
    s=score_prepared(payload,out,factory,threshold=.5,visualize=True)
    assert len(loads)==1 and digest(p)==before
    assert s['num_consistent']==1 and s['unscored_status_counts']['invalid_crop']==1
    for file in ['node_results.json','node_results.csv','scene_results.csv','summary.json','threshold_scan.csv','report.md','report.html','manifest.json']:
        assert (out/file).exists()
    html=(out/'report.html').read_text()
    assert '&lt;script&gt;chair' in html and '<script>chair</script>' not in html
    assert json.loads((out/'node_results.json').read_text())['nodes'][1]['evaluation_status']=='invalid_crop'


def test_all_missing_does_not_load_model(tmp_path):
    p=graph_file(tmp_path/'input','image',[{'id':'n0','label':'chair','grounding':{}}])
    out=tmp_path/'output';out.mkdir();payload=prepare(p,out)
    def forbidden():raise AssertionError('model not needed')
    s=score_prepared(payload,out,forbidden)
    assert s['num_evaluated']==0 and s['image_coverage']==0
    assert s['micro_average_consistency_rate'] is None


def test_relocated_image_root(tmp_path):
    inputs=tmp_path/'predictions';images=tmp_path/'images';images.mkdir()
    Image.new('RGB',(50,30),'green').save(images/'original.png')
    node={'id':'n0','label':'plant','grounding':{'bbox':[3,3,20,15]}}
    p=graph_file(inputs,'image',[node],source='/deleted/old/original.png')
    builder=ViewBuilder(read_scenes(p,images_root=str(images))[0],tmp_path/'crops')
    views,_=builder.build(node)
    assert len(views)==1 and views[0]['source_image_path']==str(images/'original.png')
    builder.close()


def test_new_aggregates_prompts_and_modality_thresholds():
    from omnisg.eval.node_consistency.encoder import label_prompt
    assert label_prompt('snow')=='a photo of snow'
    assert label_prompt('a wooden chair')=='a photo of a wooden chair'
    assert label_prompt('chairs')=='a photo of chairs'
    row=aggregate_scores([.1,.3])
    assert row['min_similarity']==.1 and row['std_similarity']==pytest.approx(.1)
    rows=[dict(scene_id='a',modality='image',**aggregate_scores([.2],threshold=.1)),
          dict(scene_id='b',modality='video',**aggregate_scores([.2],threshold=.3))]
    _,summary=summarize(rows,[dict(scene_id='a',modality='image'),dict(scene_id='b',modality='video')])
    assert summary['consistency_rate']==.5
    assert summary['by_modality']['image']['consistency_rate']==1
    assert summary['by_modality']['video']['consistency_rate']==0


def test_frame_node_and_temporal_track_selection(tmp_path):
    folder=tmp_path/'source';folder.mkdir()
    source=folder/'source.png';Image.new('RGB',(40,30),'blue').save(source)
    regions=[dict(frame=i,time=i,bbox=[2,2,20,10]) for i in range(9)]
    p=graph_file(folder,'video',[dict(id='track',label='car',grounding={'track':regions}),
                               dict(id='frame',label='car',grounding=regions[4])])
    (folder/'frame_graphs.json').write_text(json.dumps([{'kf':{'frame':i,'path':str(source)}} for i in range(9)]))
    payload=prepare(p,tmp_path/'out',max_views=3)
    frames=[v['frame'] for v in payload['nodes'][0]['prepared_views']]
    assert len(frames)==3 and all(sum(start<=v<start+3 for v in frames)==1 for start in [0,3,6])
    assert [v['frame'] for v in payload['nodes'][1]['prepared_views']]==[4]


def test_resume_scores_and_figure_exports(tmp_path):
    source=tmp_path/'source';source.mkdir();Image.new('RGB',(20,20),'red').save(source/'source_oriented.png')
    p=graph_file(source,'image',[dict(id='n0',label='chair',grounding={'bbox':[0,0,10,10]})])
    out=tmp_path/'out';out.mkdir();payload=prepare(p,out)
    score_prepared(payload,out,FakeEncoder,visualize=True)
    class NoForward(FakeEncoder):
        def score(self,*args):raise AssertionError('should use score checkpoint')
    score_prepared(payload,out,NoForward,resume=True)
    assert (out/'figures/threshold_sensitivity.png').exists()
    assert (out/'scores/image_scores.csv').exists()
    assert not (out/'calibration_template.csv').exists()


def test_distinct_unscored_reasons(tmp_path):
    from PIL import Image
    folder=tmp_path/'source';folder.mkdir()
    good=folder/'good.png';Image.new('RGB',(20,20),'red').save(good)
    broken=folder/'broken.png';broken.write_text('not an image')
    nodes=[dict(id=str(i),label='chair',grounding={}) for i in range(4)]
    p=graph_file(folder,'image',nodes)
    explicit={'nodes':{'0':[{'path':str(good),'box':[100,100,2,2]}],
                       '1':[{'path':str(broken),'box':[0,0,2,2]}],
                       '2':[{'path':str(good),'valid':False}],
                       '3':[]}}
    (folder/'node_images.json').write_text(json.dumps(explicit))
    out=tmp_path/'out';out.mkdir();payload=prepare(p,out)
    score_prepared(payload,out,lambda:None)
    statuses=[r['evaluation_status'] for r in json.loads((out/'node_results.json').read_text())['nodes']]
    assert statuses==['invalid_crop','image_load_error','no_valid_view','missing_image']
