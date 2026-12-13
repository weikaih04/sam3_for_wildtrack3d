"""Deterministic SA-V validation box tracking, with a static-initial-box baseline.

This is an explicitly scoped box metric, not the official SA-V mask J&F benchmark.
Objects visible on the first annotated frame are initialized once and propagated
without subsequent GT. Evaluates all annotated frames unless --max-frames is set.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from training.model.box_tracking.checkpoint import load_student
from training.model.box_tracking.geometry import masks_to_boxes


def box_iou(a,b):
    inter=(torch.minimum(a[...,2:],b[...,2:])-torch.maximum(a[...,:2],b[...,:2])).clamp_min(0).prod(-1)
    union=(a[...,2:]-a[...,:2]).clamp_min(0).prod(-1)+(b[...,2:]-b[...,:2]).clamp_min(0).prod(-1)-inter
    return inter/union.clamp_min(torch.finfo(torch.float32).tiny)


def frame_statistics(pred,score,target,valid,initial):
    iou=box_iou(pred.float(),target.float())
    static=box_iou(initial.float(),target.float())
    present=score>=.5
    return dict(visible=int(valid.sum()),absent=int((~valid).sum()),
                iou_sum=float(iou[valid].sum()),static_iou_sum=float(static[valid].sum()),
                gated_iou_sum=float((iou*present)[valid].sum()),
                success50=int(((iou>=.5)&valid).sum()),
                gated_success50=int(((iou>=.5)&valid&present).sum()),
                tp=int((valid&present).sum()),fp=int((~valid&present).sum()),fn=int((valid&~present).sum()))


def mask_statistics(logits, target, *, return_prediction=False):
    """Native-resolution visible-mask Jaccard; not official SA-V J&F."""
    if logits.ndim != 4 or logits.shape[1] != 1 or target.ndim != 3 or len(logits) != len(target):
        raise ValueError('Mask predictions and targets must align by object')
    pred = F.interpolate(logits.float(), target.shape[-2:], mode='bilinear', align_corners=False)[:, 0] > 0
    target = target.bool()
    valid = target.flatten(1).any(1)
    intersection = (pred & target).flatten(1).sum(1).float()
    union = (pred | target).flatten(1).sum(1).clamp_min(1)
    stats = dict(mask_iou_sum=float((intersection/union)[valid].sum()),
                mask_visible=int(valid.sum()),
                mask_absent_nonempty=int((pred.flatten(1).any(1) & ~valid).sum()))
    return (stats, pred) if return_prediction else stats


def scored_mask_fingerprint(pred):
    """Checksum the exact object-ordered binary masks used for pixel metrics."""
    if pred.ndim != 3 or pred.dtype != torch.bool:
        raise ValueError('Fingerprint expects object-ordered binary pixel masks')
    shape = np.asarray(pred.shape, dtype='<i8').tobytes()
    pixels = np.packbits(pred.cpu().numpy().reshape(-1), bitorder='little').tobytes()
    return hashlib.sha256(b'scored-mask-v1\0'+shape+pixels).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True,help='Directory containing JPEGImages_24fps and Annotations_6fps')
    p.add_argument('--student',type=Path)
    p.add_argument('--mask-checkpoint',type=Path)
    p.add_argument('--joint-checkpoint',type=Path, help='Joint mask-memory model; requires --mask-checkpoint')
    p.add_argument('--joint-output',choices=('box_head','mask'),default='box_head')
    p.add_argument('--mask-metrics', action='store_true', help='Measure visible-mask pixel IoU and nonempty masks on absent objects')
    p.add_argument('--teacher-prompt',choices=('box','mask'),default='box')
    p.add_argument('--resolution',type=int,help='Mask baseline resolution (default 672); for a student, must match its checkpoint')
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--videos',type=int,default=32,help='0 for entire official validation set')
    p.add_argument('--max-frames',type=int,default=0)
    p.add_argument('--clip-boxes',action='store_true',
                   help='Clip student predictions before memory writes and scoring')
    p.add_argument('--reference-mode',choices=('previous','initial'),default='previous',
                   help='Detector reference boxes: recurrent previous prediction (default) or fixed initial box')
    p.add_argument('--hypothesis-mode',choices=('quality','mean','0','1','2'),default='quality',
                   help='Object-token hypothesis selection (default: frozen mask quality head)')
    p.add_argument('--disable-detector-box-norm',action='store_true',
                   help='Diagnostic: replace v3 detector LayerNorm with identity at inference')
    p.add_argument('--memory-mode',choices=('predicted','gt'),default='predicted',
                   help='Memory write for oracle diagnostics (default: predicted student box)')
    p.add_argument('--presence-threshold',type=float,default=None,
                   help='Override student sigmoid presence threshold (default: checkpoint/teacher, usually 0.5)')
    ref_group = p.add_mutually_exclusive_group()
    ref_group.add_argument('--hold-reference-on-absence',dest='hold_reference_on_absence',
                           action='store_true',help='Keep the previous detector anchor when object presence is below threshold (default)')
    ref_group.add_argument('--no-hold-reference-on-absence',dest='hold_reference_on_absence',
                           action='store_false',help='Disable absence anchor retention for ablations')
    p.set_defaults(hold_reference_on_absence=True)
    a=p.parse_args()
    if a.resolution is not None and a.resolution <= 0:
        p.error('Resolution must be positive')
    rank=int(os.environ.get('RANK',0));world=int(os.environ.get('WORLD_SIZE',1))
    torch.set_num_threads(4);torch.cuda.set_device(int(os.environ.get('LOCAL_RANK',0)))
    out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    if bool(a.student) == bool(a.mask_checkpoint):
        p.error('Supply exactly one of --student or --mask-checkpoint')
    if a.joint_checkpoint and not a.mask_checkpoint:
        p.error('--joint-checkpoint requires --mask-checkpoint')
    if a.mask_metrics and not a.mask_checkpoint:
        p.error('--mask-metrics requires a mask-capable model')
    if a.mask_checkpoint:
        from training.model.box_tracking.mask_baseline import MaskToBoxBaseline
        model=MaskToBoxBaseline(a.mask_checkpoint,image_size=a.resolution or 672,prompt=a.teacher_prompt,
            joint_checkpoint=a.joint_checkpoint, output_kind=a.joint_output if a.joint_checkpoint else 'mask',
            return_mask_logits=a.mask_metrics)
    else:
        model=load_student(a.student,device='cuda')
        if a.disable_detector_box_norm:
            if not hasattr(model.decoder, 'box_norm'):
                p.error('--disable-detector-box-norm requires a detector_rect_v3 student')
            model.decoder.box_norm = torch.nn.Identity()
        if a.presence_threshold is not None:
            if not 0.0 < a.presence_threshold < 1.0:
                p.error('Presence threshold must be strictly between 0 and 1')
            # The tracker compares logits internally; expose the user-facing
            # sigmoid threshold while preserving the checkpoint buffer dtype.
            threshold_logit=float(np.log(a.presence_threshold/(1.0-a.presence_threshold)))
            model.object_score_logit_threshold.fill_(threshold_logit)
        if a.clip_boxes:
            model.clip_boxes = True
        model.decoder.hypothesis_mode = a.hypothesis_mode
        model.hold_reference_on_absence = a.hold_reference_on_absence
        if a.memory_mode == 'gt':
            model.allow_eval_memory_overrides = True
        if a.resolution is not None and a.resolution != model.image_size:
            p.error('Requested resolution differs from the student checkpoint architecture')
    gtroot=a.root/'Annotations_6fps';imroot=a.root/'JPEGImages_24fps'
    names=sorted(p.name for p in gtroot.iterdir() if p.is_dir())
    if a.videos:names=names[:a.videos]
    reports=[]
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        for name in names[rank::world]:
            objdirs=sorted(p for p in (gtroot/name).iterdir() if p.is_dir())
            paths=sorted({p.name for d in objdirs for p in d.glob('*.png')})
            if a.max_frames:paths=paths[:a.max_frames]
            state=None;initial=None;ids=None;stats=[];predictions=[]
            for index,filename in enumerate(paths):
                imgpath=imroot/name/(Path(filename).stem+'.jpg')
                with Image.open(imgpath) as im:
                    width,height=im.size
                    image=np.array(im.convert('RGB').resize((model.image_size,model.image_size),Image.Resampling.BILINEAR),copy=True)
                masks=[]
                for d in objdirs:
                    maskpath=d/filename
                    if maskpath.exists():
                        with Image.open(maskpath) as im:mask=np.array(im)>0
                    else:mask=np.zeros((height,width),dtype=bool)
                    masks.append(torch.from_numpy(mask))
                targets,valid=masks_to_boxes(torch.stack(masks))
                if state is None:
                    ids=valid.nonzero().flatten()
                    if not len(ids):continue
                    initial=targets[ids].cuda()
                    state=model.new_state(len(ids),'cuda',num_frames=len(paths)-index)
                target=targets[ids].cuda();valid=valid[ids].cuda()
                inputs=torch.from_numpy(image).permute(2,0,1).float().cuda().unsqueeze(0)/127.5-1
                if a.mask_checkpoint:
                    result=model.step(inputs,state,
                        initial_boxes=initial if state.frame_idx==0 else None,
                        initial_masks=torch.stack(masks)[ids].cuda() if state.frame_idx==0 and a.teacher_prompt=='mask' else None)
                else:
                    feat,pos=model.encode_images(inputs)
                    kwargs = dict(initial_boxes=initial if state.frame_idx==0 else None)
                    if a.memory_mode == 'gt' and state.frame_idx > 0:
                        kwargs.update(memory_boxes=target, memory_presence=valid.float().unsqueeze(-1))
                    result=model.step_features(feat,pos,state,**kwargs)
                    if a.reference_mode == 'initial':
                        from sam3.model.box_ops import box_xyxy_to_cxcywh
                        state.reference_boxes = box_xyxy_to_cxcywh(initial.float()).detach()
                    elif a.memory_mode == 'gt' and state.frame_idx > 1:
                        # The oracle memory write also updates the detector
                        # reference. Restore the normal predicted-box reference
                        # to isolate memory-bank quality.
                        from sam3.model.box_ops import box_xyxy_to_cxcywh
                        state.reference_boxes = box_xyxy_to_cxcywh(result['boxes'].float()).detach()
                score=result['object_score_logits'].sigmoid().squeeze(-1)
                if state.frame_idx>1:
                    stats.append(frame_statistics(result['boxes'],score,target,valid,initial))
                    prediction = dict(frame=Path(filename).stem,boxes=result['boxes'].cpu().tolist(),scores=score.cpu().tolist())
                    if a.mask_metrics:
                        mask_stats, scored_masks = mask_statistics(result['mask_logits'], torch.stack(masks)[ids].to(inputs.device), return_prediction=True)
                        stats[-1].update(mask_stats)
                        prediction['scored_mask_sha256'] = scored_mask_fingerprint(scored_masks)
                    predictions.append(prediction)
            totals={k:sum(s[k] for s in stats) for k in stats[0]} if stats else {}
            record=dict(video=name,initialized_objects=0 if ids is None else len(ids),annotated_objects=len(objdirs),
                        object_ids=[] if ids is None else [objdirs[i].name for i in ids.tolist()],
                        scored_frames=len(stats),totals=totals)
            reports.append(record)
            (out/f'{name}.json').write_text(json.dumps(record|dict(predictions=predictions))+'\n')
            print(json.dumps(record),flush=True)
    (out/f'rank{rank}.json').write_text(json.dumps(reports,indent=2)+'\n')
    if world>1:
        torch.distributed.init_process_group('gloo');torch.distributed.barrier()
    if rank==0:
        allreports=[]
        for r in range(world):allreports+=json.loads((out/f'rank{r}.json').read_text())
        if sorted(r['video'] for r in allreports)!=names:raise ValueError('Incomplete validation coverage')
        keys=['visible','absent','iou_sum','gated_iou_sum','static_iou_sum','success50','gated_success50','tp','fp','fn']
        if a.mask_metrics:
            keys += ['mask_iou_sum', 'mask_visible', 'mask_absent_nonempty']
        total={k:sum(r['totals'].get(k,0) for r in allreports) for k in keys}
        visible=max(total['visible'],1)
        summary=dict(protocol='SA-V val; annotated 6fps frames; first-visible-frame objects only; first frame excluded; no corrections',
                     student=str(a.student.resolve()) if a.student else None,
                     mask_checkpoint=str(a.mask_checkpoint.resolve()) if a.mask_checkpoint else None,
                     initial_prompt=a.teacher_prompt if a.mask_checkpoint else 'box',
                     model_kind=('joint_mask_memory_'+a.joint_output if a.joint_checkpoint else
                                 'official_mask_to_box' if a.mask_checkpoint else 'box_student'),
                     joint_checkpoint=str(a.joint_checkpoint.resolve()) if a.joint_checkpoint else None,
                     image_size=model.image_size,videos=len(names),max_frames=a.max_frames,
                     clip_boxes=bool(getattr(model, 'clip_boxes', False)),
                     box_readout=getattr(model, 'box_readout', 'box_student'),
                     reference_policy=getattr(model, 'reference_policy', a.reference_mode),
                     mean_visible_iou=total['iou_sum']/visible,static_visible_iou=total['static_iou_sum']/visible,
                     mean_visible_gated_iou=total['gated_iou_sum']/visible,
                     success50=total['success50']/visible,gated_success50=total['gated_success50']/visible,
                     presence_f1=2*total['tp']/max(2*total['tp']+total['fp']+total['fn'],1),totals=total)
        if a.mask_metrics:
            assert total['mask_visible'] == total['visible']
            summary.update(mean_visible_mask_iou=total['mask_iou_sum']/visible,
                mask_metric_protocol='Model-resolution logits resized bilinearly to native GT size, threshold >0, Jaccard on GT-visible objects; no boundary F',
                mask_fingerprint_protocol='scored-mask-v1: shape and packed object-ordered binary masks used for native-GT pixel metrics')
        (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary),flush=True)
    if world>1:torch.distributed.destroy_process_group()


if __name__=='__main__':main()
