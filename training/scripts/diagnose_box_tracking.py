"""Post-hoc box drift and multi-object collapse diagnostics from saved evaluation.

No model rerun, future-box correction, or training data access.
"""
import argparse
from functools import partial
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image


def box(path):
 if not path.exists():return np.zeros(4),False
 with Image.open(path) as im:m=np.asarray(im)>0
 ys,xs=np.where(m)
 if len(xs)==0:return np.zeros(4),False
 h,w=m.shape;return np.array([xs.min()/w,ys.min()/h,(xs.max()+1)/w,(ys.max()+1)/h]),True

def iou(a,b):
 lo=np.maximum(a[:2],b[:2]);hi=np.minimum(a[2:],b[2:]);inter=np.maximum(hi-lo,0).prod()
 return float(inter/max(np.maximum(a[2:]-a[:2],0).prod()+np.maximum(b[2:]-b[:2],0).prod()-inter,1e-30))

def one(path, root, max_frames=0, presence_threshold=.5, drift_iou=.1):
 d=json.loads(path.read_text());dirs=sorted(p for p in (root/d['video']).iterdir() if p.is_dir())
 frames=sorted({p.name for r in dirs for p in r.glob('*.png')})
 if max_frames:frames=frames[:max_frames]
 selected=None;initial=None;bins={};separated=collapsed=0
 visible_present=absent_present=high_conf_drift=0
 previous_valid=None;reappear_count=reappear_iou=reappear_bad=reappear_present=reappear_high_bad=0
 lookup={p['frame']:(i+1,p) for i,p in enumerate(d['predictions'])}
 if len(lookup)!=len(d['predictions']):raise ValueError('Duplicate prediction frame')
 for f in frames:
  gt=[box(r/f) for r in dirs]
  if selected is None:
   selected=[i for i,(b,v) in enumerate(gt) if v]
   if not selected:selected=None;continue
   initial=[gt[i][0] for i in selected]
   previous_valid=np.ones(len(selected),dtype=bool)
   assert len(selected)==d['initialized_objects'];continue
  if Path(f).stem not in lookup:raise ValueError('Missing prediction frame')
  idx,pred=lookup[Path(f).stem]
  key='1-7' if idx<8 else '8-15' if idx<16 else '16-31' if idx<32 else '32-63' if idx<64 else '64+'
  row=bins.setdefault(key,[0,0.,0.])
  boxes=np.array(pred['boxes'])
  if boxes.shape != (len(selected),4):raise ValueError('Object count mismatch')
  targets=[gt[i] for i in selected]
  valid=np.array([v for _,v in targets],dtype=bool)
  pred_iou=np.array([iou(boxes[j],b) for j,(b,_) in enumerate(targets)])
  scores=np.asarray(pred.get('scores',[]),dtype=float)
  reappear=valid&~previous_valid
  reappear_count += int(reappear.sum())
  reappear_iou += float(pred_iou[reappear].sum())
  reappear_bad += int((reappear&(pred_iou<drift_iou)).sum())
  if scores.shape == valid.shape:
   present=scores>=presence_threshold
   visible_present += int((valid&present).sum())
   absent_present += int((~valid&present).sum())
   high_conf_drift += int((valid&present&(pred_iou<drift_iou)).sum())
   reappear_present += int((reappear&present).sum())
   reappear_high_bad += int((reappear&present&(pred_iou<drift_iou)).sum())
  previous_valid=valid
  for j,(b,v) in enumerate(targets):
   if v:row[0]+=1;row[1]+=iou(boxes[j],b);row[2]+=iou(initial[j],b)
  for j in range(len(targets)):
   for k in range(j):
    a,av=targets[j];b,bv=targets[k]
    if av and bv and iou(a,b)<.1:
     separated+=1;collapsed+=int(iou(boxes[j],boxes[k])>.5)
 if sum(v[0] for v in bins.values()) != d['totals'].get('visible',0):
  raise ValueError('Visible target coverage differs from evaluation')
 return dict(video=d['video'],objects=len(selected or []),bins=bins,separated_pairs=separated,overlapping_predictions=collapsed,
             visible_present=visible_present,absent_present=absent_present,high_conf_drift=high_conf_drift,
             reappear_count=reappear_count,reappear_iou=reappear_iou,reappear_bad=reappear_bad,
             reappear_present=reappear_present,reappear_high_bad=reappear_high_bad)

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--annotations',type=Path,required=True)
 p.add_argument('--evaluation',type=Path,required=True)
 p.add_argument('--output',type=Path,required=True)
 p.add_argument('--presence-threshold',type=float,default=.5)
 p.add_argument('--drift-iou',type=float,default=.1,
                help='IoU below which a high-confidence visible prediction is counted as drift')
 a=p.parse_args()
 summary=json.loads((a.evaluation/'summary.json').read_text())
 paths=sorted(a.evaluation.glob('sav_*.json'))
 if len(paths)!=summary['videos']:raise ValueError('Incomplete evaluation cohort')
 with ProcessPoolExecutor(max_workers=4) as pool:
  rows=list(pool.map(partial(one,root=a.annotations,max_frames=summary['max_frames'],
                             presence_threshold=a.presence_threshold,drift_iou=a.drift_iou),paths))
 bins={}
 for row in rows:
  for key,values in row['bins'].items():bins[key]=np.array(bins.get(key,[0,0,0]))+values
 visible_present=sum(r['visible_present'] for r in rows)
 absent_present=sum(r['absent_present'] for r in rows)
 high_conf_drift=sum(r['high_conf_drift'] for r in rows)
 reappear_count=sum(r['reappear_count'] for r in rows)
 reappear_iou=sum(r['reappear_iou'] for r in rows)
 reappear_bad=sum(r['reappear_bad'] for r in rows)
 reappear_present=sum(r['reappear_present'] for r in rows)
 reappear_high_bad=sum(r['reappear_high_bad'] for r in rows)
 result=dict(time_bins={k:dict(visible=int(v[0]),iou=v[1]/max(v[0],1),static_iou=v[2]/max(v[0],1)) for k,v in bins.items()},
             presence_threshold=a.presence_threshold,drift_iou=a.drift_iou,
             visible_present=visible_present,absent_present=absent_present,
             high_conf_drift=high_conf_drift,
             high_conf_drift_rate=high_conf_drift/max(visible_present,1),
             reappear_count=reappear_count,reappear_iou=reappear_iou/max(reappear_count,1),
             reappear_bad=reappear_bad,reappear_bad_rate=reappear_bad/max(reappear_count,1),
             reappear_present=reappear_present,reappear_high_bad=reappear_high_bad,
             reappear_high_bad_rate=reappear_high_bad/max(reappear_present,1),
             separated_gt_pairs=sum(r['separated_pairs'] for r in rows),
             overlapping_prediction_pairs=sum(r['overlapping_predictions'] for r in rows),videos=rows)
 a.output.parent.mkdir(parents=True,exist_ok=True)
 a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='videos'},indent=2))


if __name__=='__main__':main()
