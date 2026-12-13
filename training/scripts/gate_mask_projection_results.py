"""Reject tuned checkpoints if either native-mask or mask-to-box IoU regresses."""
import argparse
import json
import math
from pathlib import Path


def compare(baseline_dir, candidate_dir):
    summaries = {}
    cohorts = {}
    for label, folder in [('baseline', Path(baseline_dir)), ('candidate', Path(candidate_dir))]:
        summary = json.loads((folder / 'summary.json').read_text())
        if summary['model_kind'] != 'joint_mask_memory_mask':
            raise ValueError('Both evaluations must use native mask-to-box output')
        cohorts[label] = {}
        totals = {'visible': 0, 'absent': 0, 'mask_visible': 0, 'fp': 0, 'mask_absent_nonempty': 0,
                  'iou_sum': 0., 'mask_iou_sum': 0.}
        for path in sorted(folder.glob('sav_*.json')):
            video = json.loads(path.read_text())
            if video['video'] in cohorts[label]:
                raise ValueError('Duplicate video records')
            cohorts[label][video['video']] = dict(object_ids=video['object_ids'],
                frames=[p['frame'] for p in video['predictions']],
                visible=video['totals']['visible'], absent=video['totals']['absent'])
            for key in totals:
                totals[key] += video['totals'].get(key, 0)
        if len(cohorts[label]) != summary['videos']:
            raise ValueError('Incomplete evaluation')
        for key, value in totals.items():
            if not math.isclose(value, summary['totals'][key], abs_tol=1e-6):
                raise ValueError('Per-video totals disagree with summary: ' + key)
        if totals['visible'] <= 0 or totals['mask_visible'] != totals['visible']:
            raise ValueError('Mask scores must cover every visible object-frame')
        for key, numerator in [('mean_visible_iou', 'iou_sum'), ('mean_visible_mask_iou', 'mask_iou_sum')]:
            score = summary[key]
            if not math.isfinite(score) or not 0 <= score <= 1 or not math.isclose(score, totals[numerator] / totals['visible'], abs_tol=1e-9):
                raise ValueError('Invalid or inconsistent metric: ' + key)
        summaries[label] = summary
    baseline, candidate = summaries['baseline'], summaries['candidate']
    for key in ('protocol', 'image_size', 'videos', 'max_frames', 'initial_prompt',
                'mask_checkpoint', 'mask_metric_protocol', 'clip_boxes'):
        if baseline[key] != candidate[key]:
            raise ValueError('Mismatched evaluation setting: ' + key)
    if cohorts['baseline'] != cohorts['candidate']:
        raise ValueError('Video / object / frame coverage mismatch')
    deltas = {key: candidate[key] - baseline[key]
              for key in ('mean_visible_mask_iou', 'mean_visible_iou')}
    checks = {key + '_nonregression': value >= 0 for key,value in deltas.items()}
    checks['absent_false_positives_nonregression'] = candidate['totals']['fp'] <= baseline['totals']['fp']
    checks['absent_nonempty_masks_nonregression'] = candidate['totals']['mask_absent_nonempty'] <= baseline['totals']['mask_absent_nonempty']
    return dict(accepted=all(checks.values()), checks=checks, deltas=deltas,
                videos=baseline['videos'], baseline_checkpoint=baseline['joint_checkpoint'],
                candidate_checkpoint=candidate['joint_checkpoint'],
                metrics={name: {**{key:s[key] for key in deltas},
                    'absent_false_positives': s['totals']['fp'],
                    'absent_nonempty_masks': s['totals']['mask_absent_nonempty']} for name,s in summaries.items()},
                note='Empirical gate on this matched validation cohort, not a guarantee on unseen videos; not official SA-V J&F.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.baseline, args.candidate)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['accepted'] else 2)


if __name__ == '__main__':
    main()
