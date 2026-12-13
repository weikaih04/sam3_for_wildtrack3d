"""Paired video-bootstrap comparison of completed box-evaluation artifacts.

Requires identical video/frame/object coverage. Confidence intervals describe
this validation cohort only; they do not turn a short-clip pilot into a benchmark.
"""
import argparse
import json
from pathlib import Path
import numpy as np


def compare(reference,candidate,bootstrap_samples=10000,seed=31):
    reference,candidate=Path(reference),Path(candidate)
    summaries=[json.loads((p/'summary.json').read_text()) for p in (reference,candidate)]
    for key in ('protocol','videos','max_frames'):
        if summaries[0][key]!=summaries[1][key]:raise ValueError(f'Evaluation protocol mismatch: {key}')
    image_sizes={role: summary.get('image_size') for role,summary in zip(('reference','candidate'),summaries)}
    resolution_verified=all(size is not None for size in image_sizes.values())
    if resolution_verified and image_sizes['reference']!=image_sizes['candidate']:
        raise ValueError(f"Evaluation protocol mismatch: image_size {image_sizes['reference']} != {image_sizes['candidate']}")
    names=[sorted(p.stem for p in root.glob('sav_*.json')) for root in (reference,candidate)]
    if names[0]!=names[1] or len(names[0])!=summaries[0]['videos']:raise ValueError('Incomplete or different video cohorts')
    rows=[]
    for name in names[0]:
        a,b=[json.loads((root/f'{name}.json').read_text()) for root in (reference,candidate)]
        for key in ('initialized_objects','annotated_objects','scored_frames'):
            if a[key]!=b[key]:raise ValueError(f'Coverage mismatch: {name} {key}')
        if [p['frame'] for p in a['predictions']] != [p['frame'] for p in b['predictions']]:raise ValueError(f'Frame mismatch: {name}')
        for key in ('visible','absent'):
            if a['totals'].get(key,0)!=b['totals'].get(key,0):raise ValueError(f'Target coverage mismatch: {name}')
        v=a['totals'].get('visible',0)
        if v:
            rows.append((v,b['totals']['iou_sum']-a['totals']['iou_sum'],
                         b['totals']['iou_sum']-b['totals']['static_iou_sum']))
    if not rows:raise ValueError('No scored visible targets')
    rows=np.asarray(rows,dtype=np.float64)
    rng=np.random.default_rng(seed)
    boot=rows[rng.integers(0,len(rows),size=(bootstrap_samples,len(rows)))].sum(axis=1)
    result=dict(videos=len(names[0]),videos_with_visible_targets=len(rows),
                candidate_mean_visible_iou=summaries[1]['mean_visible_iou'],
                reference_mean_visible_iou=summaries[0]['mean_visible_iou'],
                static_mean_visible_iou=summaries[1]['static_visible_iou'],
                paired_iou_gain=float(rows[:,1].sum()/rows[:,0].sum()),
                gain_over_static=float(rows[:,2].sum()/rows[:,0].sum()),
                paired_gain_ci95=np.quantile(boot[:,1]/boot[:,0],[.025,.975]).tolist(),
                gain_over_static_ci95=np.quantile(boot[:,2]/boot[:,0],[.025,.975]).tolist(),
                fraction_videos_improved=float((rows[:,1]>0).mean()),
                bootstrap_samples=bootstrap_samples,seed=seed,
                resolution_verification=dict(status='verified_equal' if resolution_verified else 'missing_metadata',
                                             **image_sizes),
                scope='Paired video bootstrap on this exact evaluation cohort and frame limit; not a full tracking benchmark')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=compare(a.reference,a.candidate);a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))


if __name__=='__main__':main()
