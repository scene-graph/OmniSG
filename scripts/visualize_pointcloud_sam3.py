"""Visualize saved SAM3 masks in full source views; no model calls."""
import argparse,colorsys,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageFilter


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--candidates',required=True);p.add_argument('--output',required=True)
    args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    records=json.loads(Path(args.candidates).read_text())['candidates']
    grouped=defaultdict(list)
    for row in records:grouped[row['view']].append(row)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',19)
    small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
    previews=[];manifest=[]
    for view,rows in grouped.items():
        unique={r['mask_path']:r for r in rows};rows=list(unique.values())
        rows.sort(key=lambda r:(r['label'],r['sam3_mask_index']))
        with Image.open(rows[0]['view_path']) as im:source=im.convert('RGB')
        pixels=np.asarray(source).astype(float)
        colours=[]
        for i,row in enumerate(rows):
            rgb=tuple(round(v*255) for v in colorsys.hsv_to_rgb((i*.61803398875)%1,.8,1.))
            colours.append(rgb)
            with Image.open(row['mask_path']) as im:mask=np.asarray(im.convert('L'))>0
            pixels[mask]=pixels[mask]*.65+np.array(rgb)*.35
        overlay=Image.fromarray(pixels.clip(0,255).astype('uint8'))
        for row,color in zip(rows,colours):
            with Image.open(row['mask_path']) as im:mask=im.convert('L')
            boundary=mask.filter(ImageFilter.MaxFilter(3))
            interior=mask.filter(ImageFilter.MinFilter(3))
            outline=np.asarray(boundary)>np.asarray(interior)
            layer=np.asarray(overlay).copy();layer[outline]=color;overlay=Image.fromarray(layer)
        # All drawing follows enlargement so strokes stay thin.
        scale=2;overlay=overlay.resize((source.width*scale,source.height*scale),Image.Resampling.LANCZOS)
        header=64;legend_w=600
        canvas=Image.new('RGB',(overlay.width+legend_w,overlay.height+header),'white')
        canvas.paste(overlay,(0,header));draw=ImageDraw.Draw(canvas)
        draw.text((12,12),f'{view}: {len(rows)} accepted SAM3 masks (before fusion)',font=font,fill='black')
        draw.text((overlay.width+12,header),'ID / category / SAM3 score',font=font,fill='black')
        for i,(row,color) in enumerate(zip(rows,colours)):
            x0,y0,x1,y1=[int(v*scale) for v in row['bbox_xyxy']]
            draw.rectangle((x0,y0+header,x1,y1+header),outline=color,width=2)
            text=str(i+1)
            label_y=max(header,y0+header-22)
            draw.rectangle((x0,label_y,x0+len(text)*14+6,label_y+22),fill='white')
            draw.text((x0+2,label_y),text,font=small,fill='black')
            y=header+40+i*32
            draw.rectangle((overlay.width+12,y,overlay.width+32,y+20),fill=color)
            draw.text((overlay.width+42,y),f"{i+1:02d}  {row['label']}  {row['mask_score']:.3f}",font=font,fill='black')
        path=out/f'{view}_sam3_full.png';canvas.save(path)
        overlay.save(out/f'{view}_masks_only.png')
        previews.append(canvas)
        manifest.append({'view':view,'mask_count':len(rows),'image':str(path),
            'masks':[{'id':i+1,'label':r['label'],'score':r['mask_score'],'mask_path':r['mask_path']} for i,r in enumerate(rows)]})
    cols=2;cell_w=1100;cell_h=max(round(p.height*cell_w/p.width) for p in previews)
    sheet=Image.new('RGB',(cols*cell_w,((len(previews)+cols-1)//cols)*cell_h),'white')
    for i,panel in enumerate(previews):
        panel=panel.resize((cell_w,round(panel.height*cell_w/panel.width)),Image.Resampling.LANCZOS)
        sheet.paste(panel,((i%cols)*cell_w,(i//cols)*cell_h))
    sheet.save(out/'all_views_sam3.jpg',quality=95)
    (out/'index.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps({'views':len(manifest),'masks':sum(v['mask_count'] for v in manifest),'output':str(out)}))


if __name__=='__main__':main()
