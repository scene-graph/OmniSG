"""Target images from saved predictions; no new cameras or model inference."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from .io import resolve_file,digest
from ...vision.rle import decode_mask


def valid_box(box):
    if not isinstance(box,(list,tuple)) or len(box)!=4:return False
    return all(isinstance(v,(int,float)) and math.isfinite(v) for v in box) and box[2]>0 and box[3]>0


def target_crop(image,box=None,mask=None,margin=.1):
    """Crop a target without annotations and pad to square without stretching."""
    image=ImageOps.exif_transpose(image).convert('RGB')
    width,height=image.size
    if mask is not None:
        mask=np.asarray(mask,dtype=bool)
        if mask.shape!=(height,width) or not mask.any():raise ValueError('empty/mismatched target mask')
        yy,xx=np.nonzero(mask)
        x,y,w,h=int(xx.min()),int(yy.min()),int(xx.max()-xx.min()+1),int(yy.max()-yy.min()+1)
        visible=int(mask.sum())
    elif valid_box(box):
        x,y,w,h=map(float,box)
        visible=None
    else:raise ValueError('no valid predicted bbox or mask')
    x0,y0=max(0,math.floor(x)),max(0,math.floor(y))
    x1,y1=min(width,math.ceil(x+w)),min(height,math.ceil(y+h))
    if x1<=x0 or y1<=y0:raise ValueError('bbox outside image')
    if visible is None:visible=(x1-x0)*(y1-y0)
    pad=margin*max(x1-x0,y1-y0)
    crop_box=(max(0,math.floor(x0-pad)),max(0,math.floor(y0-pad)),
              min(width,math.ceil(x1+pad)),min(height,math.ceil(y1+pad)))
    crop=image.crop(crop_box)
    if mask is not None:
        keep=mask[crop_box[1]:crop_box[3],crop_box[0]:crop_box[2]]
        pixels=np.asarray(crop).copy();pixels[~keep]=128;crop=Image.fromarray(pixels)
    unpadded=crop.size
    edge=max(crop.size)
    square=Image.new('RGB',(edge,edge),(128,128,128))
    square.paste(crop,((edge-crop.width)//2,(edge-crop.height)//2))
    return square,{'crop_bbox_xyxy':list(crop_box),'visible_pixels':visible,
        'source_size':[width,height],'unpadded_size':list(unpadded),'prepared_size':list(square.size),
        'target_highlighting':'neutral_background_mask' if mask is not None else 'bbox_context'}


class ViewBuilder:
    def __init__(self,scene,output_dir,margin=.1,max_views=None,min_visible_pixels=1):
        self.scene=scene;self.base=Path(scene['prediction_path']).parent
        self.out=Path(output_dir);self.out.mkdir(parents=True,exist_ok=True)
        self.margin=margin;self.max_views=max_views;self.min_pixels=min_visible_pixels
        self.images_root=Path(scene['images_root']) if scene.get('images_root') else None
        self.art=Path(scene['artifacts_root']) if scene.get('artifacts_root') else self.base/'3d'
        if not (self.art/'node_first').is_dir() and (self.art/'3d').is_dir():self.art=self.art/'3d'
        self.bases=[self.base,self.art,self.art.parent,Path.cwd()]
        if self.images_root:self.bases.insert(0,self.images_root)
        self.maps={};self.archives={};self.frame_cache={};self.cap=None
        self.pc_provenance=None;self.pc_candidates={};self.explicit={};self.video_frames={}
        node_images=self.base/'node_images.json'
        if node_images.exists():self.explicit=json.loads(node_images.read_text()).get('nodes',{})
        if scene['modality']=='pointcloud':self._load_pc()
        if scene['modality']=='video':self._load_video()

    def _load_pc(self):
        folder=self.art/'node_first'
        if (folder/'final_instances.json').exists() and (folder/'backprojected_candidates.json').exists():
            instances=json.loads((folder/'final_instances.json').read_text())['instances']
            self.pc_provenance=instances
            self.pc_candidates={r['candidate_id']:r for r in json.loads((folder/'backprojected_candidates.json').read_text())['candidates']}

    def _load_video(self):
        roots=[self.base,self.base/'video']
        if self.images_root:roots=[self.images_root]+roots
        if self.scene.get('artifacts_root'):roots.insert(0,Path(self.scene['artifacts_root']))
        for root in roots:
            file=root/'frame_graphs.json'
            if file.exists():
                for row in json.loads(file.read_text()):
                    kf=row.get('kf',{});path=resolve_file(kf.get('path'),[root,self.base,Path.cwd()])
                    if path:self.video_frames[int(kf['frame'])]=path

    def _point_ids(self,node):
        uri=(node.get('grounding') or {}).get('point_indices_uri')
        file=resolve_file(uri,self.bases)
        if file is None:return None
        key=str(file)
        if key not in self.archives:
            with np.load(file,allow_pickle=False) as z:self.archives[key]={k:z[k] for k in z.files}
        return self.archives[key].get(node['id'])

    def _pc_sources(self,node):
        # Existing original-pipeline crops are genuinely node-specific.
        if node['id'].startswith('n') and node['id'][1:].isdigit():
            i=int(node['id'][1:])
            crops=sorted(self.art.glob(f'crop_i{i}_v*.jpg'))
            if crops:return [{'path':str(p),'view_id':p.stem,'dedicated':True,'policy':'existing_node_crop'} for p in crops]
        points=self._point_ids(node)
        if points is None:return []
        sources=[]
        # Provenance IDs are validated against the graph's actual saved point sets.
        if self.pc_provenance is not None:
            idxs=self.art/'node_first/final_instances.npz'
            if idxs.exists():
                with np.load(idxs,allow_pickle=False) as z:
                    for i,instance in enumerate(self.pc_provenance):
                        key=f'instance_{i:04d}'
                        if key in z and np.array_equal(np.sort(z[key]),np.sort(points)):
                            sources=[self.pc_candidates[o] for o in instance.get('observations',[]) if o in self.pc_candidates]
                            break
        if not sources and self.images_root:
            sources=[{'view_path':str(p),'view':p.stem.removeprefix('view_')} for p in sorted(self.images_root.glob('view_*')) if p.suffix.lower() in ['.png','.jpg','.jpeg']]
        result=[];seen=set()
        for source in sources:
            path=resolve_file(source.get('view_path'),self.bases)
            if self.images_root and self.images_root.is_dir() and source.get('view_path'):
                relocated=self.images_root/Path(source['view_path']).name
                if relocated.is_file():path=relocated.resolve()
            if path is None:continue
            if str(path) in seen:continue
            seen.add(str(path))
            mapfile=path.with_name(path.stem+'_render_maps.npz')
            if not mapfile.exists() and self.images_root:
                mapfile=self.images_root/(path.stem+'_render_maps.npz')
            if not mapfile.exists():continue
            if str(mapfile) not in self.maps:
                with np.load(mapfile,allow_pickle=False) as z:self.maps[str(mapfile)]=z['point_index'].copy()
            mapping=self.maps[str(mapfile)]
            mask=np.isin(mapping,points) & (mapping>=0)
            result.append({'path':str(path),'view_id':source.get('view',path.stem),'mask':mask,
                'visible_pixels':int(mask.sum()),'policy':'final_instance_index_map',
                'render_map_path':str(mapfile)})
        return result

    def _image_sources(self,node):
        source=None
        if self.images_root and self.images_root.is_file():source=self.images_root
        if source is None:
            for base in ([self.images_root] if self.images_root else [])+[self.base]:
                if base and (base/'source_oriented.png').exists():source=base/'source_oriented.png';break
        if source is None:
            recorded=self.scene['graph']['meta'].get('source_file')
            if self.images_root and self.images_root.is_dir() and recorded:
                relocated=self.images_root/Path(recorded).name
                if relocated.is_file():source=relocated.resolve()
            if source is None:source=resolve_file(recorded,self.bases)
        if source is None:return []
        grounding=node.get('grounding') or {}
        item={'path':str(source),'view_id':'image','box':grounding.get('bbox'),'policy':'predicted_image_region'}
        if grounding.get('mask_rle'):item['mask_rle']=grounding['mask_rle']
        return [item]

    def _video_sources(self,node):
        result=[]
        grounding=node.get('grounding') or {}
        regions=grounding.get('track')
        if regions is None:
            regions=[grounding] if isinstance(grounding.get('frame'),int) else []
        for region in regions:
            if not isinstance(region.get('frame'),int) or region['frame']<0:continue
            if not valid_box(region.get('bbox')) and not region.get('mask_rle'):continue
            item={'frame':region['frame'],'view_id':f"frame_{region['frame']:06d}",
                'box':region.get('bbox'),'mask_rle':region.get('mask_rle'),
                'policy':'predicted_video_track','frame_time':region.get('time')}
            item['visible_pixels']=region['bbox'][2]*region['bbox'][3] if valid_box(region.get('bbox')) else 0
            if region['frame'] in self.video_frames:item['path']=str(self.video_frames[region['frame']])
            result.append(item)
        return result

    def _open(self,item):
        if item.get('path'):
            path=resolve_file(item['path'],self.bases)
            if path is None:raise FileNotFoundError(item['path'])
            with Image.open(path) as im:return ImageOps.exif_transpose(im).convert('RGB'),str(path)
        if 'frame' in item:
            frame=item['frame']
            if frame in self.frame_cache:return self.frame_cache[frame].copy(),self.frame_cache[(frame,'path')]
            source=resolve_file(self.scene['graph']['meta'].get('source_file'),self.bases)
            if source is None:raise FileNotFoundError('video source and saved frame missing')
            import cv2
            if self.cap is None:self.cap=cv2.VideoCapture(str(source))
            self.cap.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,pixels=self.cap.read()
            if not ok:raise ValueError('cannot decode predicted frame')
            image=Image.fromarray(cv2.cvtColor(pixels,cv2.COLOR_BGR2RGB))
            path=self.out/f'decoded_frame_{frame:06d}.png';image.save(path)
            self.frame_cache[frame]=image;self.frame_cache[(frame,'path')]=str(path)
            return image.copy(),str(path)
        raise FileNotFoundError('no usable target image')

    def build(self,node):
        if node['id'] in self.explicit:
            sources=[dict(item,policy='explicit_node_image') if isinstance(item,dict) else {'path':item,'policy':'explicit_node_image','dedicated':True} for item in self.explicit[node['id']]]
        else:
            sources={'image':self._image_sources,'video':self._video_sources,'pointcloud':self._pc_sources}[self.scene['modality']](node)
        # Ranking is purely geometric; no SigLIP score is available here.
        def rank(item):
            if 'mask' in item:return float(item['mask'].sum())
            if item.get('mask_rle'):
                try:return float(decode_mask(item['mask_rle']).sum())
                except (ValueError,IndexError):return -1.
            if item.get('visible_pixels') is not None:return float(item['visible_pixels'])
            if valid_box(item.get('box')):return item['box'][2]*item['box'][3]
            if item.get('dedicated'):
                try:
                    with Image.open(item['path']) as im:return float(im.width*im.height)
                except OSError:return -1.
            return 0.
        sources=sorted(sources,key=lambda v:(-rank(v),str(v.get('view_id',v.get('path','')))))
        # Focus is computed on target evidence, never from model similarity.
        if self.scene['modality']=='video':
            for item in sources:
                try:
                    image,_=self._open(item)
                    target,_=target_crop(image,item.get('box'),decode_mask(item['mask_rle']) if item.get('mask_rle') else None,0)
                    pixels=np.asarray(target.convert('L').resize((64,64)),dtype=float)
                    item['focus_proxy']=float(np.var(np.diff(pixels,axis=0))+np.var(np.diff(pixels,axis=1)))
                except (OSError,ValueError,TypeError,KeyError,IndexError):item['focus_proxy']=0.
        def video_quality(item):
            return rank(item)*(0.5+0.5*item.get('focus_proxy',0)/(item.get('focus_proxy',0)+100.))
        # Temporal bins ensure broad time coverage; area ranks frames within each bin.
        if self.scene['modality']=='video' and self.max_views and len(sources)>self.max_views:
            ordered=sorted(sources,key=lambda v:v.get('frame',0))
            bins=np.array_split(np.arange(len(ordered)),self.max_views)
            preferred=[max((ordered[int(i)] for i in group),key=video_quality) for group in bins if len(group)]
            sources=preferred+[v for v in sources if all(v is not x for x in preferred)]
        views=[];rejected=[];seen=set()
        if not sources:rejected.append({'view_id':None,'reason':'no_saved_target_image_or_usable_projection_map'})
        for item in sources:
            if self.max_views and len(views)>=self.max_views:break
            try:
                if item.get('valid') is False:raise ValueError('source view marked invalid')
                image,path=self._open(item)
                mask=item.get('mask')
                if item.get('mask_rle'):mask=decode_mask(item['mask_rle'])
                if item.get('dedicated') or (item.get('policy')=='explicit_node_image' and not item.get('box') and mask is None):
                    crop,meta=target_crop(image,[0,0,image.width,image.height],margin=0)
                else:crop,meta=target_crop(image,item.get('box'),mask,self.margin)
                if meta['visible_pixels']<self.min_pixels:raise ValueError('insufficient visible pixels')
                # Keep distinct camera/frame observations even if their pixels happen to be identical.
                key=(path,item.get('frame'),tuple(meta['crop_bbox_xyxy']))
                if key in seen:continue
                seen.add(key)
                token=hashlib.sha256((node['id']+str(key)).encode()).hexdigest()[:16]
                dest=self.out/(token+'.png');crop.save(dest)
                views.append({'view_id':item.get('view_id',Path(path).stem),'image_path':str(dest.resolve()),
                    'source_image_path':path,'source_sha256':digest(path),'prepared_sha256':digest(dest),
                    'preprocessing_policy':item['policy'],'focus_proxy':item.get('focus_proxy'),'frame':item.get('frame'),
                    'selection_area_proxy':'mask_pixels' if mask is not None else 'bbox_or_upstream_crop',
                    'render_map_path':item.get('render_map_path'),'camera_parameters_reference':next((str(root/'camera_poses.json') for root in [Path(path).parent,self.art] if (root/'camera_poses.json').exists()),None),**meta})
            except (OSError,ValueError,TypeError,KeyError,IndexError) as exc:
                rejected.append({'view_id':item.get('view_id'),'status':'missing_image' if isinstance(exc,FileNotFoundError) else 'image_load_error' if isinstance(exc,OSError) else 'no_valid_view' if 'marked invalid' in str(exc) or 'insufficient visible' in str(exc) else 'invalid_crop','reason':f'{type(exc).__name__}: {exc}'})
        return views,rejected

    def close(self):
        if self.cap is not None:self.cap.release()
        self.maps.clear();self.archives.clear();self.frame_cache.clear()
