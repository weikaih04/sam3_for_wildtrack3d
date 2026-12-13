"""Controlled teacher-source ablations on a diagnostic fixed-token cache.

No native weights or production training changes. Ground-truth and native-mask
teacher choices are diagnostic controls, not deployed tracking modes.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from sam3.model.model_misc import MLP
from training.model.box_tracking.aligned_modules import predict_reference_boxes
from training.scripts.diagnose_native_mask_readout_fit import fixed_readout_loss, frame_average_weights
from training.scripts.evaluate_box_tracking import box_iou


def native_teacher_boxes(cache, evaluation):
    summary=json.loads((evaluation/'summary.json').read_text())
    if summary['clip_ids'] != cache['clip_ids']:
        raise ValueError('Native teacher evaluation must match every frame and object identity')
    boxes, valid = [], []
    for cohort in cache['clip_ids']:
        row=json.loads((evaluation/f"{cohort['video']}_clip{cohort['clip']}.json").read_text())
        if row['object_ids']!=cohort['object_ids'] or row['frames']!=cohort['frames']:
            raise ValueError('Native teacher per-clip frame/object identities differ')
        for frame,pred in zip(cohort['frames'][1:],row['predictions'],strict=True):
            if pred['frame'] != frame:
                raise ValueError('Native teacher frame ordering differs')
            b=torch.tensor(pred['mask_boxes'],dtype=torch.float32)
            if b.shape!=(len(cohort['object_ids']),4) or not torch.isfinite(b).all():
                raise ValueError('Invalid native teacher box geometry or object count')
            present=torch.tensor(pred['scores'])>.5
            boxes.append(b); valid.append(present & (b[:,2:]>b[:,:2]).all(-1))
    return torch.cat(boxes), torch.cat(valid)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--teacher-source',choices=('official','native','ground_truth'),required=True)
    p.add_argument('--native-evaluation',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=1280)
    a=p.parse_args()
    if a.steps<1: p.error('--steps must be positive')
    torch.set_num_threads(4)
    cache=torch.load(a.cache,map_location='cpu',weights_only=False)
    v=cache['values']
    if a.teacher_source=='native':
        if a.native_evaluation is None: p.error('Native teacher requires --native-evaluation')
        v['teacher'],v['teacher_valid']=native_teacher_boxes(cache,a.native_evaluation)
    elif a.teacher_source=='ground_truth':
        v['teacher'],v['teacher_valid']=v['gt'].clone(),v['visible'].clone()
    v={k:x.cuda() for k,x in v.items()}
    readout=nn.ModuleDict(dict(head=MLP(256,256,4,3),norm=nn.LayerNorm(256))).cuda()
    readout.load_state_dict(cache['initial_readout'],strict=True)
    regular=[p for n,p in readout.named_parameters() if n.startswith('head.') and 'bias' not in n]
    no_decay=[p for n,p in readout.named_parameters() if not(n.startswith('head.') and 'bias' not in n)]
    optim=torch.optim.AdamW([dict(params=regular,weight_decay=.1),dict(params=no_decay,weight_decay=0)],lr=1e-4)
    ranges=cache['ranges']
    weights=frame_average_weights(v['visible'],ranges),frame_average_weights(v['teacher_valid'],ranges)
    history=[]
    for step in range(a.steps+1):
        optim.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred=predict_reference_boxes(readout['head'],readout['norm'],v['token'],v['reference']).clamp(0,1)
            loss=fixed_readout_loss(pred,v['gt'],v['visible'],v['teacher'],v['teacher_valid'],ranges,weights)
        assert torch.isfinite(loss)
        if step%128==0 or step==a.steps:
            with torch.no_grad(): iou=box_iou(pred,v['gt'])[v['visible']].mean()
            history.append(dict(step=step,loss=float(loss.detach()),box_iou=float(iou)))
            print(json.dumps(history[-1]),flush=True)
        if step==a.steps: break
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in readout.parameters())
        torch.nn.utils.clip_grad_norm_(readout.parameters(),.1)
        for g in optim.param_groups:
            g['lr']=1e-5+.5*(1e-4-1e-5)*(1+np.cos(np.pi*step/a.steps))
        optim.step()
    report=dict(protocol='DIAGNOSTIC: fixed tokens and fixed training clips, V2 head+LayerNorm only; not tracker training or validation',
                cache=str(a.cache),teacher_source=a.teacher_source,clip_ids=cache['clip_ids'],
                visible=int(v['visible'].sum()),absent=int((~v['visible']).sum()),
                teacher_box_iou=float(box_iou(v['teacher'],v['gt'])[v['visible']].mean()),
                history=history,steps=a.steps,production_checkpoint_exported=False,
                loss_source_sha256=hashlib.sha256(Path(fixed_readout_loss.__code__.co_filename).read_bytes()).hexdigest(),
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__': main()
