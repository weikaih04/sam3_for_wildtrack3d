"""Frozen evaluation archive tooling; consumes saved predictions, never trains a model."""
import json, subprocess, html
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import argparse
parser=argparse.ArgumentParser(description='Reproduce the frozen 2026-09-15 box-tracking evaluation archive.')
parser.add_argument('--workspace',type=Path,required=True,help='Directory containing sam3.1-training and data/sa-v')
parser.add_argument('--ffmpeg',default='ffmpeg')
a=parser.parse_args()
R=a.workspace.resolve()
D=R/'data/sa-v/extracted/sav_val/sav_val'
O=R/'sam3.1-training/outputs'
OUT=O/'val_gallery_1008'
OUT.mkdir(parents=True,exist_ok=True)
S=O/'eval_1008_geomkd_32'; T=O/'eval_mask_box_32'
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
colors=['#ffcf40','#3bcaff','#fb76b9','#a9eb67','#bca2ff']
selected=[(f.stem,'Full evaluation cohort') for f in sorted(S.glob('sav_*.json'))]
def dashed(draw,b,color):
 x0,y0,x1,y1=map(int,b)
 for x in range(x0,x1,12):
  for y in (y0,y1):draw.line((x,y,min(x+6,x1),y),fill=color,width=2)
 for y in range(y0,y1,12):
  for x in (x0,x1):draw.line((x,y,x,min(y+6,y1)),fill=color,width=2)
def iou(a,b):
 a=np.array(a);b=np.array(b);inter=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
 return float(inter/max(1e-12,np.maximum(0,a[2:]-a[:2]).prod()+np.maximum(0,b[2:]-b[:2]).prod()-inter))
cards=[]
for name,reason in selected:
 records=[json.loads((p/f'{name}.json').read_text()) for p in (S,T)]
 preds=[{q['frame']:q for q in r['predictions']} for r in records]
 assert list(preds[0])==list(preds[1])
 objdirs=sorted(p for p in (D/'Annotations_6fps'/name).iterdir() if p.is_dir())
 frames=sorted({p.stem for d in objdirs for p in d.glob('*.png')})
 for first in frames:
  ids=[]
  for i,d in enumerate(objdirs):
   p=d/(first+'.png')
   if p.exists():
    with Image.open(p) as m:
     if np.asarray(m).any():ids.append(i)
  if ids:break
 assert len(ids)==records[0]['initialized_objects']
 W,H=1280,540
 proc=subprocess.Popen([a.ffmpeg,'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','6','-i','-','-an','-c:v','libx264','-threads','2','-preset','fast','-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/f'{name}.mp4')],stdin=subprocess.PIPE)
 curves=[[],[]]
 keys=list(preds[0]);best_poster=None
 for t,frame in enumerate(keys):
  with Image.open(D/'JPEGImages_24fps'/name/(frame+'.jpg')) as src:
   ow,oh=src.size;im=src.convert('RGB');im.thumbnail((640,438));iw,ih=im.size
  gt=[]
  for i in ids:
   p=objdirs[i]/(frame+'.png');box=None
   if p.exists():
    with Image.open(p) as m:yy,xx=np.where(np.asarray(m)>0)
    if len(xx):box=[xx.min()/ow,yy.min()/oh,(xx.max()+1)/ow,(yy.max()+1)/oh]
   gt.append(box)
  canvas=Image.new('RGB',(W,H),'#101827');draw=ImageDraw.Draw(canvas)
  for c,title in enumerate(['Box tracker | input 1008','Mask-to-box | input 672']):
   ox=c*640+(640-iw)//2;oy=44+(438-ih)//2
   canvas.paste(im,(ox,oy));draw.text((c*640+12,12),title,fill='white',font=font)
   vals=[]
   for j,i in enumerate(ids):
    color=colors[j%len(colors)];b=preds[c][frame]['boxes'][j];score=preds[c][frame]['scores'][j]
    if gt[j] is not None:
     g=gt[j];dashed(draw,(ox+g[0]*iw,oy+g[1]*ih,ox+g[2]*iw,oy+g[3]*ih),color);vals.append(iou(b,g))
    xy=[ox+b[0]*iw,oy+b[1]*ih,ox+b[2]*iw,oy+b[3]*ih]
    draw.rectangle(xy,outline=color,width=3)
    draw.text((max(c*640,min(c*640+540,xy[0])),max(45,min(452,xy[1]-20))),f'ID {i} p={score:.2f}',font=small,fill=color,stroke_width=2,stroke_fill='black')
   value=float(np.mean(vals)) if vals else None;curves[c].append(value)
   label=f'Visible IoU: {value:.1%}' if value is not None else 'No visible GT object'
   draw.text((c*640+12,488),label,font=small,fill='white')
  elapsed=(int(frame)-int(first))/24
  draw.text((12,514),f'{name} | t={elapsed:.2f}s | dashed = GT, solid = prediction | all predicted boxes shown',font=small,fill='#cbd5e1')
  if t==min(12,len(keys)-1):canvas.save(OUT/f'{name}.jpg')
  proc.stdin.write(canvas.tobytes())
 proc.stdin.close();assert proc.wait()==0
 card=dict(video=name,reason=reason,duration=(int(keys[-1])-int(first))/24,objects=len(ids),frames=len(keys),ious=[r['totals']['iou_sum']/r['totals']['visible'] for r in records],curves=curves)
 cards.append(card);print(name,card['duration'],card['ious'],flush=True)
summary=json.loads((S/'summary.json').read_text())
reports=[json.loads(p.read_text()) for p in S.glob('sav_*.json')]
durations=[(int(r['predictions'][-1]['frame'])-int(r['predictions'][0]['frame'])+4)/24 for r in reports]
(OUT/'selection.json').write_text(json.dumps(dict(student=summary,selection='All 32 videos in the completed evaluation, sorted by video ID; no selection or omissions',duration_range_seconds=[min(durations),max(durations)],cards=cards),indent=2))
articles=[]
for c in cards:
 paths=[]
 for curve,col in zip(c['curves'],['#4ad9cb','#ffa951']):
  pts=' '.join(f'{i/max(1,len(curve)-1)*1000:.1f},{95-v*85:.1f}' for i,v in enumerate(curve) if v is not None)
  paths.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" points="{pts}"/>')
 articles.append(f'''<article><h2>{c['reason']} · {c['video']}</h2><p>{c['duration']:.1f} 秒 · {c['objects']} 个初始目标 · IoU：box {c['ious'][0]:.1%} / mask→box {c['ious'][1]:.1%}</p><video controls preload="metadata" poster="{c['video']}.jpg" src="{c['video']}.mp4"></video><p>逐帧可见目标平均 IoU：青色 box，橙色 mask→box（横轴从视频开始到结束）</p><svg viewBox="0 0 1000 100"><path d="M0 52.5H1000" stroke="#526079" stroke-dasharray="5 5"/> {''.join(paths)}</svg></article>''')
(OUT/'index.html').write_text('''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Box tracker · SA-V val 可视化</title><style>body{background:#0b1220;color:#edf2fa;font:16px/1.65 system-ui;max-width:1280px;margin:auto;padding:28px}h1,h2{line-height:1.3}p{color:#c4cede}article{background:#131e30;border:1px solid #304057;padding:20px;border-radius:14px;margin:26px 0}video,svg{width:100%;display:block}video{border-radius:8px}b{color:#fff}</style><h1>Box tracker：SA-V validation 实际效果</h1><p>当前已完成验证的 1008 模型：<b>IoU 57.78% · Success@0.5 63.87%</b>，32 段视频，全部标注帧，无截断。只用初始框，后续无人工修正；评测传播频率为 6 fps，播放保持原时间速度，无音频。</p><p>这些视频约 2.3–38.3 秒，不构成分钟级长视频验证。以下包含本次评测的全部 32 段视频，按视频 ID 排列。分数属于这 32 段视频，尚不能证明其他数据集泛化。</p><p>左：box tracker 1008 输入；右：现有 mask→box baseline 672 输入。两者使用相同初始框、视频和时间点，但分辨率不同，因此这里只作当前系统效果对照，不能当成同分辨率消融。虚线是 GT，实线是预测；颜色对应目标 ID，p 是存在置信度。低置信度框也显示。</p>'''+''.join(articles)+'</html>')
