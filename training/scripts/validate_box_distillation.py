"""Real SA-V + official weights: bounded optimizer smoke, not a tracking benchmark."""
import argparse
import json
from pathlib import Path
from training.model.box_tracking.checkpoint import student_format
import random
import time
import numpy as np
import torch
from hydra import initialize_config_module, compose
from hydra.utils import instantiate
from training.dataset.vos_raw_dataset import MP4RawDataset
from training.dataset.vos_dataset import VOSDataset
from training.dataset.vos_sampler import RandomUniformSampler
from training.utils.data_utils import collate_fn
from training.model.box_tracking.distillation import MultiplexBoxDistillation, BoxDistillationLoss
from training.model.box_tracking.geometry import masks_to_boxes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--mask-checkpoint',required=True)
    p.add_argument('--resolution',type=int,default=224)
    p.add_argument('--frames',type=int,default=3)
    p.add_argument('--objects',type=int,default=2)
    p.add_argument('--steps',type=int,default=2)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--memory-fraction',type=float,default=.5)
    p.add_argument('--use-rope-real',action='store_true')
    p.add_argument('--memory-source',choices=['predicted','teacher'],default='predicted')
    p.add_argument('--box-variant',choices=['legacy_v2','detector_rect_v3'],default='legacy_v2')
    args=p.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('Full mask-teacher smoke requires CUDA')
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    torch.set_num_threads(4);torch.manual_seed(31);np.random.seed(31);random.seed(31)
    with initialize_config_module(config_module='training.configs',version_base=None):
        cfg=compose(config_name='sam3_multiplex/sam31_sav_box_distill',
                    overrides=[f'scratch.resolution={args.resolution}'])
    raw=MP4RawDataset(args.root/'train.jsonl',args.root)
    dataset=VOSDataset(instantiate(cfg.vos.train_transforms),False,raw,
                       RandomUniformSampler(args.frames,args.objects),1)
    batch=collate_fn([dataset[0]],dict_key='all').to('cuda')
    model=MultiplexBoxDistillation(args.mask_checkpoint,image_size=args.resolution,
                                    use_rope_real=args.use_rope_real, memory_source=args.memory_source,
                                    box_variant=args.box_variant).to('cuda').train()
    loss_fn=BoxDistillationLoss()
    optim=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4)
    history=[];start=time.time()
    for _ in range(args.steps):
        optim.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            outputs=model(batch)
            losses=loss_fn(*outputs[0])
        loss=losses['core_loss']
        if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
        loss.backward()
        if any(p.grad is not None for p in model.teacher.parameters()):raise ValueError('Teacher received gradients')
        gradients={}
        for name,module in [('box_head',model.student.decoder.box_head),
                            ('box_memory',model.student.memory_encoder.box_downsampler if args.box_variant=='detector_rect_v3' else model.student.memory_encoder.geometry_proj),
                            ('memory_attention',model.student.memory_attention)]:
            grads=[p.grad for p in module.parameters() if p.grad is not None]
            if not grads or not all(torch.isfinite(g).all() for g in grads):raise ValueError(f'Invalid {name} gradients')
            gradients[name]=sum(g.abs().sum().item() for g in grads)
            if gradients[name]<=0:raise ValueError(f'No gradient in {name}')
        torch.nn.utils.clip_grad_norm_(model.student.parameters(),1.)
        optim.step()
        history.append({k:v.detach().item() for k,v in losses.items()})
        print(json.dumps(dict(step=len(history),loss=history[-1],gradient_l1=gradients)),flush=True)
    model.eval()
    # Future annotation must only affect the loss, never either model's predictions.
    altered=batch.clone()
    altered.masks[1:]=0
    with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
        original_outputs=model(batch)[0][0]
        altered_outputs=model(altered)[0][0]
    for original, changed in zip(original_outputs,altered_outputs):
        for key in ('boxes','object_score_logits','teacher_boxes','teacher_logits','memory'):
            torch.testing.assert_close(original[key],changed[key],rtol=1e-5,atol=1e-6)
    boxes,_=masks_to_boxes(batch.masks[0])
    with torch.autocast('cuda',dtype=torch.bfloat16):
        prediction=model.student.track(batch.flat_img_batch,boxes)
    if len(prediction)!=args.frames or not all(torch.isfinite(x['boxes']).all() for x in prediction):
        raise ValueError('Standalone mask-free inference failed')
    report=dict(state='passed',model_format=student_format(model.student),video=raw.records[0]['video_id'],resolution=args.resolution,
                frames=args.frames,objects=len(boxes),optimizer_steps=args.steps,
                use_rope_real=args.use_rope_real,memory_source=args.memory_source,
                losses=history,mask_free_inference=True,teacher_frozen=True,
                future_gt_causality=True,
                seconds=time.time()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)

if __name__=='__main__':main()
