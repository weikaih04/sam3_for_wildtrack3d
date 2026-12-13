"""Real 1008 multi-object mask-memory parity and V2 KD optimizer validation."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_module
from hydra.utils import instantiate

from training.dataset.box_vos_dataset import InitialBoxVOSDataset
from training.dataset.vos_raw_dataset import MP4RawDataset
from training.dataset.vos_sampler import RandomUniformSampler
from training.model.box_tracking.mask_baseline import MaskToBoxBaseline
from training.model.mask_memory_v2 import MaskMemoryV2Distillation, NativeMaskV2Loss
from training.scripts.validate_multiplex_official_parity import load_clip, make_runner, capture_step, compare
from training.utils.data_utils import collate_fn


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--val-root', type=Path, required=True)
    p.add_argument('--official', required=True)
    p.add_argument('--v2', required=True)
    p.add_argument('--native', required=True)
    p.add_argument('--student', help='Full joint weights; new-policy initialization preserves the trained head')
    p.add_argument('--teacher-checkpoint', help='Optional fitted native mask teacher checkpoint')
    p.add_argument('--reference-policy', choices=('self', 'previous_mask'), default='self')
    p.add_argument('--batch-videos', type=int, default=1)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(4); torch.manual_seed(31); random.seed(31); np.random.seed(31)
    torch.backends.cudnn.benchmark = False
    name, ids, frames, images, masks, boxes = load_clip(a.val_root, None, 4)
    model = MaskMemoryV2Distillation(a.official, a.v2, a.native,
                                    student_checkpoint_path=a.student, reference_policy=a.reference_policy,
                                    teacher_checkpoint_path=a.teacher_checkpoint).cuda().eval()
    baseline = MaskToBoxBaseline(a.official, image_size=1008, joint_checkpoint=a.student or a.native)
    current = make_runner(model.student, 'box')
    states = [x.new_state(len(ids), 'cuda', len(images)) for x in (baseline, current)]
    teacher_runner=make_runner(model.teacher,'box') if a.teacher_checkpoint else None
    teacher_state=teacher_runner.new_state(len(ids),'cuda',len(images)) if teacher_runner else None
    report = dict(passed=False, video=name, objects=ids, parity=[], losses=[],
                  reference_policy=a.reference_policy, batch_videos=a.batch_videos,
                  teacher_checkpoint=a.teacher_checkpoint, self_teacher_parity=[],
                  protocol='1008px, native mask memory, exact first box prompt, no later corrections')
    masks, boxes = masks.cuda(), boxes.cuda()
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for frame, image in zip(frames, images):
            left = capture_step(baseline, states[0], image.cuda(), boxes, masks)
            right = capture_step(current, states[1], image.cuda(), boxes, masks)
            result = compare(left, right, 0., 0.)
            assert all(x['passed'] for x in result.values()), 'Readout changed native mask recurrence'
            if teacher_runner is not None:
                teacher_capture=capture_step(teacher_runner,teacher_state,image.cuda(),boxes,masks)
                equality=compare(teacher_capture,right,0.,0.)
                assert all(x['passed'] for x in equality.values()), 'Self-teacher initialization differs from student native recurrence'
                report['self_teacher_parity'].append(dict(frame=frame,passed=True,
                    max_abs=max(x['max_abs'] for x in equality.values())))
            report['parity'].append(dict(frame=frame, passed=True,
                                         max_abs=max(x['max_abs'] for x in result.values())))
            # Perturb the readout after the first frame. Native masks, pointers,
            # presence and spatial memories must remain bitwise unchanged.
            for parameter in model.student.box_head.parameters(): parameter.add_(.01)
    # Restore the exact trained V2 readout before the optimizer check.
    from training.model.mask_memory_v2 import load_v2_readout, load_joint_tracking_weights
    if a.student:
        load_joint_tracking_weights(model.student, a.student)
    else:
        load_v2_readout(model.student, a.v2)
    del baseline, current, states, teacher_runner, teacher_state
    with initialize_config_module(config_module='training.configs', version_base=None):
        cfg = compose(config_name='sam3_multiplex/sam31_sav_native_mask_v2')
    raw = MP4RawDataset(a.root/'train.jsonl', a.root)
    dataset = InitialBoxVOSDataset(instantiate(cfg.vos.train_transforms), False, raw,
                                  RandomUniformSampler(8, 2), 1)
    batch = collate_fn([dataset[i] for i in range(a.batch_videos)], dict_key='all').to('cuda')
    loss_fn = NativeMaskV2Loss()
    model.train()
    optim = torch.optim.AdamW([p for p in model.student.parameters() if p.requires_grad],
                             lr=5e-7, weight_decay=.1)
    for step in range(2):
        optim.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            results = model(batch)
            assert len(results) == a.batch_videos
            individual = [loss_fn(outputs, targets) for outputs, targets in results]
            losses = {k:sum(x[k] for x in individual)/len(individual) for k in individual[0]}
        assert all(torch.isfinite(x) for x in losses.values()), 'Nonfinite V2/native loss'
        losses['core_loss'].backward()
        gradients = {}
        for label, module in [('box_head', model.student.box_head), ('box_norm', model.student.box_norm),
                              ('memory_attention', model.student.transformer.encoder),
                              ('mask_decoder', model.student.sam_mask_decoder)]:
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            assert grads and all(torch.isfinite(g).all() for g in grads), label
            gradients[label] = sum(g.abs().sum().item() for g in grads)
            assert gradients[label] > 0, label
        assert all(p.grad is None for p in model.teacher.parameters()), 'Teacher received gradients'
        torch.nn.utils.clip_grad_norm_(model.student.parameters(), .1)
        optim.step()
        report['losses'].append({k: float(v.detach()) for k, v in losses.items()})
        print(json.dumps(dict(step=step, losses=report['losses'][-1], gradients=gradients)), flush=True)
    model.eval()
    altered = batch.clone(); altered.masks[1:] = 0
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        before = model(batch)
        after = model(altered)
    for (left_frames,_), (right_frames,_) in zip(before, after):
        for left, right in zip(left_frames, right_frames):
            for key in ('pred_boxes', 'pred_masks_high_res', 'maskmem_features', 'obj_ptr',
                        'object_score_logits', 'teacher_boxes', 'teacher_logits', 'next_box_reference'):
                if key in left:
                    torch.testing.assert_close(left[key], right[key], rtol=0., atol=0.)
    report.update(passed=True, teacher_frozen=True, future_gt_causality=True,
                  optimizer_steps=2, training_video=raw.records[0]['video_id'],
                  training_videos=[raw.records[i]['video_id'] for i in range(a.batch_videos)])
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__': main()
