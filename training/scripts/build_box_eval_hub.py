"""Frozen evaluation archive tooling; consumes saved predictions, never trains a model."""
import json,sys,shutil,hashlib
from pathlib import Path
import argparse
parser=argparse.ArgumentParser(description='Reproduce the frozen 2026-09-15 box-tracking evaluation archive.')
parser.add_argument('--workspace',type=Path,required=True,help='Directory containing sam3.1-training and data/sa-v')
parser.add_argument('--hub-repo',type=Path,help='Research Hub checkout (required for packaging or publishing)')
a=parser.parse_args()
R=a.workspace.resolve();H=a.hub_repo.resolve() if a.hub_repo else R/'research-hub-publish';G=R/'sam3.1-training/outputs/val_gallery_1008'
sys.path.insert(0,str(H));from render_report import build_report
out=H/'reports/wildtrack3d';assets=out/'assets/sav-val-2026-09-15';assets.mkdir(parents=True,exist_ok=True)
x=json.loads((G/'selection.json').read_text())
public=[]
for c in x['cards']:
 reason='Full evaluation cohort'
 c=dict(c);c['reason']=reason
 for ext in ('mp4','jpg'):shutil.copyfile(G/f'{c["video"]}.{ext}',assets/f'{c["video"]}.{ext}')
 public.append(c)
summary=x['student'].copy();summary['student']='v3_1008_geomkd/student_1008.pt'
evidence=dict(date='2026-09-15',model=summary,selection='All 32 videos in the completed evaluation, sorted by video ID; no omissions.',duration_range_seconds=x['duration_range_seconds'],cases=public)
(assets/'results.json').write_text(json.dumps(evidence,indent=2)+'\n')
sections=[dict(h='At a glance',html='''<div class="key win">The box-only tracker produces useful continuous tracking on SA-V validation clips, with visible success and failure cases available below.</div><div class="key warn">Long-video robustness remains unverified. This report covers short clips and uses different input resolutions for the student and baseline.</div>'''),dict(h='Evaluation snapshot',html='''<table><tr><th>System</th><th>Input</th><th>Visible box IoU</th><th>Success @ 0.5</th><th>Presence F1</th></tr><tr><td>Box tracker</td><td>1008 × 1008</td><td><b>57.78%</b></td><td>63.87%</td><td>89.59%</td></tr><tr><td>Mask-to-box baseline</td><td>672 × 672</td><td>61.27%</td><td>65.98%</td><td>86.64%</td></tr><tr><td>Student − baseline</td><td>Different resolutions</td><td>−3.49 pp</td><td>−2.12 pp</td><td>+2.94 pp</td></tr></table><ul><li>Custom box-tracking metrics, not official SA-V mask J&amp;F.</li><li>Same videos, initial boxes, scored frames, and objects. This is a system comparison, not a same-resolution architecture ablation.</li><li>Snapshot: <code>v3_1008_geomkd/student_1008.pt</code>. Later tuning runs are outside this report.</li></ul>'''),dict(h='What was actually tested',html='''<table><tr><th>Coverage</th><th>Protocol</th></tr><tr><td>32 validation videos</td><td>First 32 video IDs in sorted order; all annotated frames, no frame cap</td></tr><tr><td>2.3–38.3 seconds</td><td>Clip duration; no minute-scale sequence in this cohort</td></tr><tr><td>6 fps propagation</td><td>Annotated frames from the 24 fps image release; real-time-speed playback</td></tr><tr><td>4,868 visible / 1,202 absent object-frames</td><td>Objects visible at initialization only; initialization frame excluded from scores</td></tr><tr><td>One initial box per object</td><td>No later corrections; predictions feed subsequent tracker memory</td></tr></table><ul><li>Success means IoU ≥ 0.5 on visible target frames, without presence gating. Presence F1 is reported separately.</li><li>Video-level IoU averages visible object-frames. The curves below average visible objects at each frame, so their unweighted mean can differ.</li><li>This validation cohort has been used during model development; results are not an untouched test-set estimate.</li></ul>''')]
rows=''.join(f'<tr><td><a href="#video-{c["video"]}">{c["video"]}</a></td><td>{c["duration"]:.1f}</td><td>{c["objects"]}</td><td>{c["ious"][0]:.1%}</td><td>{c["ious"][1]:.1%}</td></tr>' for c in public)
sections.append(dict(h='All 32 videos · index',html='<table><tr><th>Video</th><th>Seconds</th><th>Objects</th><th>Box IoU</th><th>Mask-to-box IoU</th></tr>'+rows+'</table>'))
for i,c in enumerate(public,1):
 name=c['video'];prefix='assets/sav-val-2026-09-15/'
 paths=[]
 for curve,col in zip(c['curves'],['#078b83','#bd5b00']):
  segments=[];pts=[]
  for k,v in enumerate(curve):
   if v is None:
    if pts:segments.append(pts);pts=[]
   else:pts.append(f'{40+k/max(1,len(curve)-1)*930:.1f},{110-v*95:.1f}')
  if pts:segments.append(pts)
  paths.extend(f'<polyline fill="none" stroke="{col}" stroke-width="2" points="{" ".join(s)}"/>' for s in segments)
 chart=f'''<svg viewBox="0 0 1000 150" role="img" aria-label="Per-frame visible-object IoU over the clip"><path d="M40 15V110H970" fill="none" stroke="#999"/><path d="M40 62.5H970" stroke="#bbb" stroke-dasharray="5 5"/><g font-size="13" fill="#555"><text x="4" y="20">1.0</text><text x="4" y="67">0.5</text><text x="4" y="114">0.0</text><text x="40" y="133">Start</text><text x="890" y="133">{c['duration']:.1f} seconds</text></g>{''.join(paths)}</svg>'''
 body=f'''<div id="video-{name}"></div><table><tr><th>Duration</th><th>Initial objects</th><th>Box IoU</th><th>Mask-to-box IoU</th></tr><tr><td>{c['duration']:.1f} s</td><td>{c['objects']}</td><td>{c['ious'][0]:.1%}</td><td>{c['ious'][1]:.1%}</td></tr></table><figure><video controls playsinline preload="none" style="width:100%;background:#101827;border-radius:8px" poster="{prefix}{name}.jpg" src="{prefix}{name}.mp4"></video><figcaption>{c['reason']}. Left: box tracker at 1008; right: mask-to-box at 672. Dashed boxes: ground truth; solid boxes: predictions; colors: object IDs; p: presence probability. Low-confidence predictions remain visible.</figcaption></figure><figure>{chart}<figcaption>Teal: box tracker; orange: mask-to-box. Dips show when overlap degrades; gaps indicate no visible ground-truth object.</figcaption></figure>'''
 sections.append(dict(h=f'{i} · {name}',html=body))
sections.append(dict(h='Interpretation and open questions',html='''<ul><li>All 32 videos from this completed evaluation are included below in video-ID order. This cohort is a subset of SA-V validation, not the entire validation split.</li><li>Both trackers struggle on the longest clip; the student also fails on a short clip. Duration alone does not explain the failures.</li><li>Minute-scale tracking, recovery after prolonged occlusion, and transfer to other datasets remain open questions.</li><li>A same-resolution mask-to-box baseline and broader validation are needed before attributing the remaining gap to the box head or memory design.</li><li><a href="assets/sav-val-2026-09-15/results.json">Download snapshot metrics, per-case curves, and coverage details</a>.</li><li><a href="assets/sav-val-2026-09-15/per_video_metrics.csv">Per-video metrics (CSV)</a> · <a href="assets/sav-val-2026-09-15/evaluation_predictions.json">All saved predictions and evaluation summaries (JSON)</a> · <a href="assets/sav-val-2026-09-15/provenance.json">Model provenance</a>.</li></ul>'''))
build_report(dict(title='WildTrack3D · Complete 32-video box tracker evaluation',subtitle='SA-V validation snapshot · September 15, 2026',project='wildtrack3d',tags=['2D box tracking','SA-V validation','32 video comparisons','Long-video scope'],sections=sections,footer='Frozen evaluation snapshot · 2D tracking precursor for WildTrack3D · Published from saved predictions; no model rerun for visualization.'),str(out/'sav-val-box-tracker-2026-09-15.html'),assets_dir=str(assets))
cfg=json.loads((H/'hub.json').read_text());cfg.setdefault('project_titles',{})['wildtrack3d']='WildTrack3D';(H/'hub.json').write_text(json.dumps(cfg,indent=2)+'\n')
print('Built report and copied 32 video assets')
