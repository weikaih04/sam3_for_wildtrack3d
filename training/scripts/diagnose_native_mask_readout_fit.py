"""Fit only the existing V2 readout to cached native tokens, as a diagnostic.

This deliberately fixed-token, fixed-training-clip experiment is not tracker
training or validation. It tests readout optimization without changing native
tokens, masks or memory, and never exports a production checkpoint.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn

from training.dataset.box_vos_dataset import InitialBoxVOSDataset
from training.dataset.transforms import RandomResizeAPI, ToTensorAPI, NormalizeAPI
from training.dataset.vos_raw_dataset import MP4RawDataset
from training.dataset.vos_sampler import RandomUniformSampler
from training.model.box_tracking.aligned_modules import predict_reference_boxes
from training.model.box_tracking.distillation import BoxDistillationLoss
from training.model.box_tracking.geometry import masks_to_boxes, aligned_giou
from training.model.box_tracking.mask_baseline import MaskToBoxBaseline
from training.utils.data_utils import collate_fn
from training.scripts.evaluate_box_tracking import box_iou


def frame_average_weights(valid, ranges):
    return torch.cat([valid[start:stop].float()/valid[start:stop].sum().clamp(min=1)
                      for start,stop in ranges])/len(ranges)


def fixed_readout_loss(pred, gt, visible, teacher, teacher_valid, ranges, weights=None):
    """Exact V2 box terms, averaging objects per frame, then frames per clip.

    Memory/pointer/presence/mask terms have no head dependency with frozen
    tokens. GT and teacher boxes are cached; loss weights stay 5, 5, 2.
    """
    gw, tw = weights if weights is not None else (
        frame_average_weights(visible,ranges), frame_average_weights(teacher_valid,ranges))
    return (5*((pred-gt).abs().sum(-1)*gw).sum()
            + 5*((pred-teacher).abs().sum(-1)*tw).sum()
            + 2*(((1-aligned_giou(pred,gt))*gw).sum()
                 + ((1-aligned_giou(pred,teacher))*tw).sum()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--official', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=1280)
    a = p.parse_args()
    if a.steps < 0:
        p.error('--steps must be nonnegative')
    source_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    torch.set_num_threads(4)
    raw = MP4RawDataset(a.manifest, a.root)
    chosen = {}
    for index, row in enumerate(raw.records):
        chosen.setdefault(row['video_id'], index)
    chosen = list(chosen.items())[:4]
    ds = InitialBoxVOSDataset([RandomResizeAPI(1008, square=True, consistent_transform=True),
                              ToTensorAPI(), NormalizeAPI([.5]*3, [.5]*3)],
                             False, raw, RandomUniformSampler(8, 16), 1)
    student = MaskToBoxBaseline(a.official, 1008, joint_checkpoint=a.checkpoint, output_kind='box_head')
    teacher = MaskToBoxBaseline(a.official, 1008, return_mask_logits=True)
    records, ranges, cohorts = [], [], []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for vi, (video_id, index) in enumerate(chosen):
            for clip in range(4):
                seed = 3100+1000*vi+clip
                random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                sample = ds[index]
                batch = collate_fn([sample], dict_key='all')
                initial, valid = masks_to_boxes(batch.masks[0].cuda())
                assert valid.all()
                states = [model.new_state(len(initial), 'cuda', batch.num_frames) for model in (student, teacher)]
                cohorts.append(dict(video=video_id, clip=clip, seed=seed,
                                    object_ids=[x.object_id for x in sample.frames[0].objects],
                                    frames=[f.objects[0].frame_index for f in sample.frames]))
                for frame in range(batch.num_frames):
                    image = batch.flat_img_batch[frame:frame+1].cuda()
                    results = [model.step(image, state, initial_boxes=initial if frame == 0 else None)
                               for model, state in zip((student, teacher), states)]
                    if frame == 0:
                        continue
                    out = states[0].outputs['non_cond_frame_outputs'][frame]
                    tb, tv = masks_to_boxes(results[1]['mask_logits'][:, 0] > 0)
                    tv &= results[1]['object_score_logits'].squeeze(-1) > 0
                    gt, gv = masks_to_boxes(batch.masks[frame].cuda())
                    begin = sum(len(x['token']) for x in records)
                    ranges.append((begin, begin+len(initial)))
                    records.append(dict(token=out['sam_output_token'].detach().clone().float(),
                                        reference=out['box_reference'].detach().clone().float(),
                                        gt=gt, visible=gv, teacher=tb, teacher_valid=tv))
                print(json.dumps(dict(cached_video=video_id, clip=clip)), flush=True)
    readout = nn.ModuleDict(dict(head=deepcopy(student.teacher.box_head),
                                norm=deepcopy(student.teacher.box_norm))).float().requires_grad_(True)
    values = {k:torch.cat([x[k] for x in records]) for k in records[0]}
    with torch.no_grad():
        teacher_iou = float(box_iou(values['teacher'], values['gt'])[values['visible']].mean())
    cache = a.output.with_suffix('.tokens.pt')
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(protocol='Diagnostic fixed tokens; not a production model',
                    values={k:v.cpu() for k,v in values.items()}, ranges=ranges,
                    clip_ids=cohorts, initial_readout=readout.state_dict(),
                    checkpoint=a.checkpoint, official_teacher=a.official,
                    source_sha256=source_sha256), cache)
    print(json.dumps(dict(official_teacher_box_iou=teacher_iou,
                          token_cache=str(cache))), flush=True)
    # Match the production weight-decay rules for biases and readout LayerNorm.
    regular = [p for n,p in readout.named_parameters() if n.startswith('head.') and 'bias' not in n]
    no_decay = [p for n,p in readout.named_parameters() if not (n.startswith('head.') and 'bias' not in n)]
    optimizer = torch.optim.AdamW([dict(params=regular, weight_decay=.1),
                                  dict(params=no_decay, weight_decay=0.)], lr=1e-4)
    del student, teacher, records, batch, states, out, results
    torch.cuda.empty_cache()
    history = []
    for step in range(a.steps+1):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pred = predict_reference_boxes(readout['head'], readout['norm'],
                                           values['token'], values['reference']).clamp(0,1)
            loss = fixed_readout_loss(pred, values['gt'], values['visible'],
                                     values['teacher'], values['teacher_valid'], ranges)
        assert torch.isfinite(loss)
        if step % 128 == 0 or step == a.steps:
            with torch.no_grad():
                inter = (torch.minimum(pred[:,2:], values['gt'][:,2:])-torch.maximum(pred[:,:2], values['gt'][:,:2])).clamp(min=0).prod(-1)
                union = (pred[:,2:]-pred[:,:2]).clamp(min=0).prod(-1)+(values['gt'][:,2:]-values['gt'][:,:2]).prod(-1)-inter
                iou = (inter/union.clamp(min=1e-12))[values['visible']].mean()
            history.append(dict(step=step, loss=float(loss.detach()), box_iou=float(iou)))
            print(json.dumps(history[-1]), flush=True)
        if step == a.steps:
            break
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in readout.parameters())
        torch.nn.utils.clip_grad_norm_(readout.parameters(), .1)
        for group in optimizer.param_groups:
            group['lr'] = 1e-5 + .5*(1e-4-1e-5)*(1+np.cos(np.pi*step/a.steps))
        optimizer.step()
    report = dict(protocol='DIAGNOSTIC: fixed cached native tokens, head+LayerNorm only, 16 training clips; not validation or tracker fitting',
                  checkpoint=a.checkpoint, official_teacher=a.official, clip_ids=cohorts,
                  visible=int(values['visible'].sum()), absent=int((~values['visible']).sum()),
                  steps=a.steps, history=history,
                  official_teacher_box_iou=teacher_iou, token_cache=str(cache),
                  source_sha256=source_sha256,
                  production_checkpoint_exported=False)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
