"""Render a deterministic quality-stratified SA-V cohort, with no cherry-picking."""
import argparse
import html
import json
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLORS=['#ff5555','#32dd88','#55aaff','#ffcc33','#cc66ff','#ff88cc','#33dddd','#ffaa55']

def dashed(draw, box, color):
    x0,y0,x1,y1=map(int,box)
    for x in range(x0,x1,12):
        for y in (y0,y1):draw.line((x,y,min(x+6,x1),y),fill=color,width=2)
    for y in range(y0,y1,12):
        for x in (x0,x1):draw.line((x,y,x,min(y+6,y1)),fill=color,width=2)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--student',type=Path,required=True)
    p.add_argument('--teacher-box',type=Path,required=True)
    p.add_argument('--teacher-mask',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--ffmpeg',default='ffmpeg')
    p.add_argument('--selection',type=Path,help='Reuse an archived video cohort for checkpoint comparisons')
    p.add_argument('--poster-frame-index',type=int,default=0,
                   help='Poster position in evaluated frames; use a later scored frame for the thumbnail')
    p.add_argument('--labels', nargs=3, default=['Box student', 'SAM 3.1: initial BOX', 'SAM 3.1: initial MASK'])
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.poster_frame_index < 0:
        raise ValueError('Poster frame index must be nonnegative')
    dirs=[a.student,a.teacher_box,a.teacher_mask]
    labels=a.labels
    summaries=[json.loads((d/'summary.json').read_text()) for d in dirs]
    for key in ('protocol', 'image_size', 'videos', 'max_frames'):
        if len({summary[key] for summary in summaries}) != 1:
            raise ValueError(f'Comparison protocol mismatch: {key}')
    protocol=html.escape(summaries[0]['protocol'])
    resolution=summaries[0]['image_size']; cohort=summaries[0]['videos']
    reports=[json.loads(f.read_text()) for f in sorted(a.student.glob('sav_*.json'))]
    eligible=sorted([r for r in reports if r['initialized_objects']>=2 and r['totals']['visible']],key=lambda r:(r['totals']['iou_sum']/r['totals']['visible'],r['video']))
    if not eligible:
        raise ValueError('No multi-object videos available for the comparison')
    indices=np.linspace(0,len(eligible)-1,min(6,len(eligible))).round().astype(int)
    selected=[eligible[i] for i in indices]
    selection_text='Equally spaced box-head-IoU ranks among multi-object videos; a stratified diagnostic sample, not random.'
    if a.selection:
        chosen=[row['video'] for row in json.loads(a.selection.read_text())['videos']]
        if len(chosen) != len(set(chosen)):
            raise ValueError('Duplicate videos in archived selection')
        by_name={row['video']:row for row in reports}
        selected=[by_name[name] for name in chosen]
        selection_text='Fixed video cohort reused from an earlier checkpoint; videos were not reselected using current scores.'
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
    cards=[]
    for record in selected:
        name=record['video'];records=[json.loads((d/f'{name}.json').read_text()) for d in dirs]
        preds=[{r['frame']:r for r in v['predictions']} for v in records]
        assert all(set(x)==set(preds[0]) for x in preds)
        recorded_ids=[r.get('object_ids') for r in records if 'object_ids' in r]
        if recorded_ids and any(ids != recorded_ids[0] for ids in recorded_ids):
            raise ValueError(f'Object identity mismatch in {name}')
        objdirs=sorted(d for d in (a.root/'Annotations_6fps'/name).iterdir() if d.is_dir())
        frames=sorted({f.stem for d in objdirs for f in d.glob('*.png')})
        ids=None
        for frame in frames:
            ids=[i for i,d in enumerate(objdirs) if (d/(frame+'.png')).exists() and np.asarray(Image.open(d/(frame+'.png'))).any()]
            if ids:break
        assert len(ids)==record['initialized_objects']
        output=a.output/f'{name}.mp4';poster=a.output/f'{name}.jpg'
        frame_keys=sorted(preds[0])
        poster_index=min(a.poster_frame_index,len(frame_keys)-1)
        with Image.open(a.root/'JPEGImages_24fps'/name/(sorted(preds[0])[0]+'.jpg')) as sample:
            panel_h=min(720,max(270,round(480*sample.height/sample.width/2)*2))
        canvas_h=panel_h+74
        proc=subprocess.Popen([a.ffmpeg,'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'1440x{canvas_h}','-r','6','-i','-','-an','-c:v','libx264','-threads','2','-preset','fast','-crf','23','-pix_fmt','yuv420p','-movflags','+faststart',str(output)],stdin=subprocess.PIPE)
        for t,frame in enumerate(frame_keys):
            with Image.open(a.root/'JPEGImages_24fps'/name/(frame+'.jpg')) as im:
                ow,oh=im.size;im=im.convert('RGB');im.thumbnail((480,panel_h));iw,ih=im.size
            canvas=Image.new('RGB',(1440,canvas_h),'#151923');draw=ImageDraw.Draw(canvas)
            for col,label in enumerate(labels):
                ox=col*480+(480-iw)//2;oy=42+(panel_h-ih)//2
                canvas.paste(im,(ox,oy));draw.text((col*480+10,8),label,font=font,fill='white')
                for j,i in enumerate(ids):
                    color=COLORS[j%len(COLORS)];path=objdirs[i]/(frame+'.png')
                    if path.exists():
                        with Image.open(path) as m:ys,xs=np.where(np.asarray(m)>0)
                        if len(xs):dashed(draw,(ox+xs.min()/ow*iw,oy+ys.min()/oh*ih,ox+(xs.max()+1)/ow*iw,oy+(ys.max()+1)/oh*ih),color)
                    pred=preds[col][frame];box=pred['boxes'][j];xy=(ox+box[0]*iw,oy+box[1]*ih,ox+box[2]*iw,oy+box[3]*ih)
                    # Draw every predicted box, including low-presence predictions;
                    # probability labels expose presence decisions rather than hide drift.
                    draw.rectangle(xy,outline=color,width=3)
                    draw.text((xy[0]+2,xy[1]+2),f'{i}: {pred["scores"][j]:.2f}',font=font,fill=color,stroke_width=1,stroke_fill='black')
            draw.text((10,panel_h+47),f'{name} | frame {frame} | dashed: GT; solid: prediction; label: object ID / presence',font=font,fill='white')
            if t==poster_index:canvas.save(poster)
            proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        if proc.wait():raise RuntimeError('ffmpeg failed')
        ious=[r['totals']['iou_sum']/max(r['totals']['visible'],1) for r in records]
        cards.append(dict(video=name,ious=ious,objects=len(ids),frames=len(preds[0]),
                          first_evaluated_frame=frame_keys[0],
                          initial_frame=frame_keys[0],poster_frame=frame_keys[poster_index]))
        print(json.dumps(cards[-1]),flush=True)
    rows=''.join(f'<tr><td>{html.escape(label)}</td><td>{s["mean_visible_iou"]:.1%}</td><td>{s["success50"]:.1%}</td><td>{s["presence_f1"]:.1%}</td></tr>' for label,s in zip(labels,summaries))
    videos=''.join(f'<article><h2>{c["video"]}</h2><p>IoU: {html.escape(labels[0])} {c["ious"][0]:.1%} · {html.escape(labels[1])} {c["ious"][1]:.1%} · {html.escape(labels[2])} {c["ious"][2]:.1%}</p><video controls preload="none" poster="{c["video"]}.jpg" src="{c["video"]}.mp4"></video></article>' for c in cards)
    (a.output/'index.html').write_text(f'''<!doctype html><meta charset="utf-8"><title>SA-V box tracking comparison</title><style>body{{font:16px system-ui;background:#111621;color:#eef2fa;max-width:1500px;margin:32px auto;padding:20px}}video{{width:100%}}td,th{{padding:12px;border-bottom:1px solid #455}}article{{margin-top:36px}}p{{line-height:1.6;color:#ccd}}</style><h1>SA-V validation: box tracking</h1><p>{cohort} videos; {resolution}px input. {protocol}. Each panel is labeled by model and output branch. Custom box metrics, not official mask J&amp;F.</p><table><tr><th>Model / initialization</th><th>Box IoU</th><th>Success @ .5</th><th>Presence F1</th></tr>{rows}</table><p>{html.escape(selection_text)} Dashed boxes: ground truth; solid boxes: predictions; colors identify objects consistently across panels. All predictions are shown, even when presence is low.</p>{videos}''')
    (a.output/'selection.json').write_text(json.dumps(dict(selection=selection_text,source_selection=str(a.selection) if a.selection else None,eligible=len(eligible),poster_frame_index=a.poster_frame_index,videos=cards),indent=2)+'\n')

if __name__=='__main__':main()
