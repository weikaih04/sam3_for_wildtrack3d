import torch
import json
import pytest

from training.model.box_tracking.distillation import BoxDistillationLoss
from training.model.box_tracking.geometry import masks_to_boxes
from training.scripts.diagnose_native_mask_readout_fit import fixed_readout_loss
from training.scripts.fit_cached_native_mask_readout import native_teacher_boxes


def test_cached_readout_loss_and_gradients_match_v2_with_unequal_object_counts():
    torch.manual_seed(41)
    parameter = torch.nn.Parameter(torch.randn(10, 4))
    raw = parameter.sigmoid()
    lo = raw[:, :2]
    pred = torch.cat((lo, lo+(1-lo)*raw[:, 2:]), -1)
    ranges, gt, visible, teacher, teacher_valid = [], [], [], [], []
    clips = []
    offset = 0
    for objects in (2, 3):
        frames, targets = [], []
        for frame in range(3):
            masks = torch.zeros(objects, 8, 8, dtype=torch.bool)
            masks[:, 1:4+frame, 2:6] = True
            if frame == 2:
                masks[-1] = False
            boxes, valid = masks_to_boxes(masks)
            tb = (boxes+.025).clamp(0, 1)
            tv = valid.clone()
            logits = torch.ones(objects, 1)
            output = dict(boxes=pred[offset:offset+objects] if frame else boxes,
                          teacher_boxes=tb, teacher_valid=tv,
                          object_score_logits=logits, teacher_logits=logits,
                          memory=torch.zeros(1), teacher_memory=torch.zeros(1),
                          obj_ptr=torch.zeros(objects, 4), teacher_ptr=torch.zeros(objects, 4),
                          slot_valid=torch.ones(objects, dtype=torch.bool))
            frames.append(output); targets.append(masks)
            if frame:
                ranges.append((offset, offset+objects)); offset += objects
                gt.append(boxes); visible.append(valid)
                teacher.append(tb); teacher_valid.append(tv)
        clips.append((frames, targets))
    assert offset == len(pred)
    v2 = BoxDistillationLoss(presence_weight=0, kd_presence_weight=0,
                             memory_weight=0, pointer_weight=0, initial_memory_weight=0)
    original = torch.stack([v2(frames, targets)['core_loss'] for frames, targets in clips]).mean()
    cached = fixed_readout_loss(pred, torch.cat(gt), torch.cat(visible),
                               torch.cat(teacher), torch.cat(teacher_valid), ranges)
    torch.testing.assert_close(cached, original)
    left = torch.autograd.grad(original, parameter, retain_graph=True)[0]
    right = torch.autograd.grad(cached, parameter)[0]
    torch.testing.assert_close(left, right)
    assert torch.isfinite(right).all() and right.abs().sum() > 0


def test_native_teacher_mapping_rejects_reordered_objects(tmp_path):
    cohort=dict(video='sav_test',clip=0,seed=3100,object_ids=[1,7],frames=[0,4])
    (tmp_path/'summary.json').write_text(json.dumps(dict(clip_ids=[cohort])))
    row=dict(object_ids=[7,1],frames=[0,4],predictions=[dict(frame=4,
             mask_boxes=[[.1,.2,.3,.4],[.2,.3,.4,.5]],scores=[.8,.9])])
    (tmp_path/'sav_test_clip0.json').write_text(json.dumps(row))
    with pytest.raises(ValueError,match='identities differ'):
        native_teacher_boxes(dict(clip_ids=[cohort]),tmp_path)
    row['object_ids']=[1,7]
    row['predictions'][0]['scores'][1]=.2
    (tmp_path/'sav_test_clip0.json').write_text(json.dumps(row))
    boxes,valid=native_teacher_boxes(dict(clip_ids=[cohort]),tmp_path)
    torch.testing.assert_close(boxes,torch.tensor([[.1,.2,.3,.4],[.2,.3,.4,.5]]))
    assert valid.tolist()==[True,False]
