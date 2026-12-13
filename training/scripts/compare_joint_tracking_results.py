"""Audit matched streaming evaluations before reporting mask-memory preservation.

All three inputs must include --mask-metrics. This is not official SA-V J&F.
"""
import argparse
import json
import math
from pathlib import Path


def compare(directories):
    summaries = {name: json.loads((path / 'summary.json').read_text())
                 for name, path in directories.items()}
    baseline = summaries['original']
    expected_kinds = {'original': 'official_mask_to_box',
                      'box_head': 'joint_mask_memory_box_head',
                      'mask': 'joint_mask_memory_mask'}
    cohorts = {}
    predictions = {}
    for name, path in directories.items():
        result = summaries[name]
        if result['model_kind'] != expected_kinds[name]:
            raise ValueError(f'{name}: unexpected model kind')
        for key in ('protocol', 'image_size', 'videos', 'max_frames', 'initial_prompt',
                    'mask_checkpoint', 'mask_metric_protocol'):
            if result[key] != baseline[key]:
                raise ValueError(f'{name}: mismatched {key}')
        cohort = {}
        predictions[name] = {}
        for file in sorted(path.glob('sav_*.json')):
            video = json.loads(file.read_text())
            predictions[name][video['video']] = video['predictions']
            cohort[video['video']] = dict(
                object_ids=video['object_ids'],
                frames=[frame['frame'] for frame in video['predictions']],
                visible=video['totals'].get('visible', 0),
                absent=video['totals'].get('absent', 0))
        if len(cohort) != result['videos']:
            raise ValueError(f'{name}: incomplete per-video records')
        for count in ('visible', 'absent'):
            if sum(v[count] for v in cohort.values()) != result['totals'][count]:
                raise ValueError(f'{name}: {count} summary disagrees with video records')
        cohorts[name] = cohort
    if any(cohort != cohorts['original'] for cohort in cohorts.values()):
        raise ValueError('Video, object identity, frame or visibility coverage differs')
    head, mask = summaries['box_head'], summaries['mask']
    if not head['joint_checkpoint'] or head['joint_checkpoint'] != mask['joint_checkpoint']:
        raise ValueError('Joint branches must use the same checkpoint')
    for key in ('tp', 'fp', 'fn', 'mask_visible', 'mask_absent_nonempty'):
        if head['totals'][key] != mask['totals'][key]:
            raise ValueError(f'Auxiliary output changed native recurrence: {key}')
    if not math.isclose(head['mean_visible_mask_iou'], mask['mean_visible_mask_iou'], abs_tol=1e-6):
        raise ValueError('Native mask results differ between joint output modes')
    fingerprint_protocols = [summary.get('mask_fingerprint_protocol') for summary in (head, mask)]
    fingerprints_available = any(fingerprint_protocols)
    if fingerprints_available and (not all(fingerprint_protocols) or len(set(fingerprint_protocols)) != 1):
        raise ValueError('Joint native mask fingerprint protocols differ')
    checked_frames = 0
    for video, head_frames in predictions['box_head'].items():
        for a, b in zip(head_frames, predictions['mask'][video]):
            objects = len(cohorts['box_head'][video]['object_ids'])
            for frame in (a,b):
                if len(frame['scores']) != objects or any(
                        not math.isfinite(score) or not 0 <= score <= 1 for score in frame['scores']):
                    raise ValueError(f'Invalid native presence scores: {video}/{frame["frame"]}')
            if a['scores'] != b['scores']:
                raise ValueError(f'Native presence scores differ per frame: {video}/{a["frame"]}')
            if fingerprints_available:
                hashes = [frame.get('scored_mask_sha256') for frame in (a, b)]
                if not all(isinstance(value, str) and len(value)==64
                           and all(c in '0123456789abcdef' for c in value) for value in hashes):
                    raise ValueError(f'Missing native pixel-mask fingerprint: {video}/{a["frame"]}')
                if hashes[0] != hashes[1]:
                    raise ValueError(f'Native pixel masks differ per frame: {video}/{a["frame"]}')
            checked_frames += 1
    rows = {}
    for name, result in summaries.items():
        row = {key: result[key] for key in ('mean_visible_iou', 'mean_visible_gated_iou',
               'mean_visible_mask_iou', 'presence_f1')}
        if not all(math.isfinite(value) and 0 <= value <= 1 for value in row.values()):
            raise ValueError(f'{name}: invalid metric')
        totals = result['totals']
        row.update(absent_false_positives=totals['fp'], absent_objects=totals['absent'],
                   absent_false_positive_rate=totals['fp'] / max(totals['absent'], 1),
                   absent_nonempty_masks=totals['mask_absent_nonempty'])
        rows[name] = row
    report = dict(protocol=baseline['protocol'], videos=baseline['videos'],
                joint_checkpoint=head['joint_checkpoint'], rows=rows,
                note='Matched streaming metrics; not official SA-V J&F. Box-head and mask-to-box scores are separate.')
    if fingerprints_available:
        report['native_output_verification'] = dict(
            scored_frames=checked_frames, presence_scores='exactly_equal_all_scored_frames',
            mask_pixels='bitwise_equal_all_scored_frames',
            scope='Binary output masks at native GT resolution and presence scores; not internal memory tensors or floating logits.')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('original', 'box_head', 'mask'):
        parser.add_argument('--' + name.replace('_', '-'), type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = compare({name: getattr(args, name) for name in ('original', 'box_head', 'mask')})
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
