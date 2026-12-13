"""Equal aggregate scores must not hide changed masks or presence on a frame."""
import json

import pytest
import torch

from training.scripts.compare_joint_tracking_results import compare
from training.scripts.evaluate_box_tracking import mask_statistics, scored_mask_fingerprint


def test_equal_iou_different_pixels_have_different_fingerprints():
    target = torch.ones(1, 2, 2, dtype=torch.bool)
    a, b = torch.full((1,1,2,2), -1.), torch.full((1,1,2,2), -1.)
    a[0,0,0,0] = 1.; b[0,0,1,1] = 1.
    stats_a, pixels_a = mask_statistics(a, target, return_prediction=True)
    stats_b, pixels_b = mask_statistics(b, target, return_prediction=True)
    assert stats_a == stats_b == mask_statistics(a, target)
    assert stats_a['mask_iou_sum'] == .25
    assert scored_mask_fingerprint(pixels_a) != scored_mask_fingerprint(pixels_b)
    assert scored_mask_fingerprint(pixels_a) == scored_mask_fingerprint(pixels_a.clone())


def test_fingerprint_preserves_geometry_and_object_order():
    pixels = torch.tensor([[[True, False, False, False]],
                           [[False, False, False, True]]])
    assert scored_mask_fingerprint(pixels) != scored_mask_fingerprint(pixels.flip(0))
    assert scored_mask_fingerprint(pixels) != scored_mask_fingerprint(pixels.reshape(2,2,2))


def write_comparison(root, *, fingerprints=True):
    directories = {}
    for name, kind in [('original','official_mask_to_box'),
                       ('box_head','joint_mask_memory_box_head'), ('mask','joint_mask_memory_mask')]:
        directory = root/name; directory.mkdir()
        totals = {'visible':2,'absent':0,'tp':1,'fp':0,'fn':1,
                  'mask_visible':2,'mask_absent_nonempty':0}
        summary = {'model_kind':kind,'protocol':'fixture','image_size':1008,'videos':1,
                   'max_frames':0,'initial_prompt':'box','mask_checkpoint':'official.pt',
                   'mask_metric_protocol':'fixture pixels','joint_checkpoint':'same.pt' if name!='original' else None,
                   'totals':totals,'mean_visible_iou':.5,'mean_visible_gated_iou':.25,
                   'mean_visible_mask_iou':.25,'presence_f1':2/3}
        frames = [{'frame':'00004','boxes':[[0,0,1,1]],'scores':[.9]},
                  {'frame':'00008','boxes':[[0,0,1,1]],'scores':[.1]}]
        if fingerprints and name!='original':
            summary['mask_fingerprint_protocol']='scored-mask-v1'
            for frame in frames: frame['scored_mask_sha256']='a'*64
        (directory/'summary.json').write_text(json.dumps(summary))
        (directory/'sav_fixture.json').write_text(json.dumps({
            'video':'sav_fixture','object_ids':['000'],'totals':totals,'predictions':frames}))
        directories[name] = directory
    return directories


def mutate_frame(directories, change):
    file = directories['mask']/'sav_fixture.json'
    record = json.loads(file.read_text()); change(record['predictions'])
    file.write_text(json.dumps(record))


def test_complete_comparison_checks_every_scored_frame(tmp_path):
    result = compare(write_comparison(tmp_path))
    verification = result['native_output_verification']
    assert verification['scored_frames']==2
    assert verification['mask_pixels']=='bitwise_equal_all_scored_frames'
    assert verification['presence_scores']=='exactly_equal_all_scored_frames'


def test_presence_swaps_cannot_hide_behind_equal_total_f1(tmp_path):
    directories = write_comparison(tmp_path)
    def swap(frames): frames[0]['scores'],frames[1]['scores']=frames[1]['scores'],frames[0]['scores']
    mutate_frame(directories,swap)
    with pytest.raises(ValueError,match='presence scores differ per frame'):
        compare(directories)


def test_equal_mean_mask_iou_cannot_hide_different_pixels(tmp_path):
    directories = write_comparison(tmp_path)
    mutate_frame(directories,lambda frames:frames[0].update(scored_mask_sha256='b'*64))
    with pytest.raises(ValueError,match='pixel masks differ per frame'):
        compare(directories)


def test_missing_one_frame_fingerprint_cannot_claim_pixel_verification(tmp_path):
    directories = write_comparison(tmp_path)
    mutate_frame(directories,lambda frames:frames[0].pop('scored_mask_sha256'))
    with pytest.raises(ValueError,match='Missing native pixel-mask fingerprint'):
        compare(directories)


def test_legacy_comparison_does_not_claim_unrecorded_pixel_equality(tmp_path):
    result = compare(write_comparison(tmp_path,fingerprints=False))
    assert 'native_output_verification' not in result


@pytest.mark.parametrize('scores', [[], [float('nan')]])
def test_invalid_presence_arrays_cannot_claim_verification(tmp_path,scores):
    directories = write_comparison(tmp_path)
    mutate_frame(directories,lambda frames:frames[0].update(scores=scores))
    with pytest.raises(ValueError,match='Invalid native presence scores'):
        compare(directories)
