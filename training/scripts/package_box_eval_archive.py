"""Frozen evaluation archive tooling; consumes saved predictions, never trains a model."""
from pathlib import Path
import json,csv,hashlib
import argparse
parser=argparse.ArgumentParser(description='Reproduce the frozen 2026-09-15 box-tracking evaluation archive.')
parser.add_argument('--workspace',type=Path,required=True,help='Directory containing sam3.1-training and data/sa-v')
parser.add_argument('--hub-repo',type=Path,help='Research Hub checkout (required for packaging or publishing)')
a=parser.parse_args()
R=a.workspace.resolve();O=R/'sam3.1-training/outputs';A=(a.hub_repo.resolve() if a.hub_repo else R/'research-hub-publish')/'reports/wildtrack3d/assets/sav-val-2026-09-15'
S=O/'eval_1008_geomkd_32';T=O/'eval_mask_box_32'
names=sorted(p.stem for p in S.glob('sav_*.json'));assert len(names)==32
bundles={};rows=[]
for label,source in [('box',S),('mask_to_box',T)]:
 summary=json.loads((source/'summary.json').read_text())
 for key in ['student','mask_checkpoint']:
  if summary.get(key):summary[key]=Path(summary[key]).name
 records=[json.loads((source/f'{n}.json').read_text()) for n in names]
 bundles[label]={'summary':summary,'videos':records}
for i,n in enumerate(names):
 s,t=[bundles[k]['videos'][i] for k in ['box','mask_to_box']]
 assert [p['frame'] for p in s['predictions']]==[p['frame'] for p in t['predictions']]
 row={'video':n,'scored_frames':s['scored_frames'],'initial_objects':s['initialized_objects']}
 for label,r in [('box',s),('mask_to_box',t)]:
  z=r['totals'];row.update({label+'_iou':z['iou_sum']/max(1,z['visible']),label+'_success50':z['success50']/max(1,z['visible']),label+'_presence_f1':2*z['tp']/max(1,2*z['tp']+z['fp']+z['fn'])})
 rows.append(row)
A.mkdir(parents=True,exist_ok=True)
(A/'evaluation_predictions.json').write_text(json.dumps(bundles,separators=(',',':'))+'\n')
with (A/'per_video_metrics.csv').open('w') as f:
 writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
contract=json.loads((O/'v3_1008_geomkd/contract.json').read_text())
(A/'provenance.json').write_text(json.dumps(dict(model='v3_1008_geomkd/student_1008.pt',training_revision=contract.get('revision'),training_source_sha256=contract.get('source_sha256'),evaluation_summary_sha256={k:hashlib.sha256((p/'summary.json').read_bytes()).hexdigest() for k,p in [('box',S),('mask_to_box',T)]},snapshot_note='Frozen 32-video evaluation; later tuning excluded.'),indent=2)+'\n')
print('Packaged 32 paired videos, metrics CSV, predictions JSON, and provenance')
