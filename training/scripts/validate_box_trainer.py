"""Run one tiny epoch through the actual Trainer/DDP and optionally resume it.

Launch with torchrun inside a Slurm GPU step. Uses a separate training-only pilot
manifest without editing the complete SA-V manifest. This is an integration test.
"""
import argparse
import json
import os
from pathlib import Path
from training.model.box_tracking.checkpoint import STUDENT_FORMAT
import torch
from hydra import compose, initialize_config_module
from hydra.utils import instantiate
from omegaconf import OmegaConf
from training.utils.train_utils import register_omegaconf_resolvers


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--mask-checkpoint',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--resolution',type=int,default=672)
    parser.add_argument('--memory-fraction',type=float,default=.15)
    args=parser.parse_args()
    rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE'])
    local=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction,device=local)
    torch.set_num_threads(4)
    root=args.root.resolve();output=args.output_dir.resolve();output.mkdir(parents=True,exist_ok=True)
    checkpoint=output/'checkpoints/checkpoint.pt'
    if checkpoint.exists()!=args.resume:raise ValueError('Fresh/resume flag disagrees with checkpoint presence')
    manifest=output/'pilot_train.jsonl'
    # All ranks independently derive identical contents; only rank 0 publishes.
    rows=[]
    with (root/'train.jsonl').open() as handle:
        for _ in range(world):rows.append(next(handle))
    if rank==0:manifest.write_text(''.join(rows))
    register_omegaconf_resolvers()
    with initialize_config_module(config_module='training.configs',version_base=None):
        cfg=compose(config_name='sam3_multiplex/sam31_sav_box_distill')
    cfg.dataset.root=str(root);cfg.dataset.manifest=str(manifest);cfg.dataset.multiplier=1
    cfg.paths.checkpoint=str(args.mask_checkpoint.resolve());cfg.paths.log_dir=str(output)
    cfg.scratch.resolution=args.resolution;cfg.scratch.num_train_workers=2
    cfg.scratch.num_epochs=2 if args.resume else 1
    cfg.trainer.logging.log_freq=1
    cfg.trainer.checkpoint.save_freq=0
    cfg.launcher.gpus_per_node=world
    # Constructor sets up the process group and a barrier before dataset iteration.
    trainer=instantiate(cfg.trainer,_recursive_=False)
    initial_steps=trainer.steps['train']
    if initial_steps != int(args.resume):raise ValueError('Trainer did not restore step counter')
    trainer.run()
    torch.distributed.barrier()
    if rank==0:
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if any(k.startswith('teacher.') for k in saved['model']):raise ValueError('Frozen teacher saved twice')
        if not any(k.startswith('student.backbone.') for k in saved['model']):raise ValueError('Backbone not saved')
        if saved['steps']['train'] != initial_steps+1:raise ValueError('Unexpected optimizer step count')
        if not saved['optimizer']['state']:raise ValueError('Optimizer state missing')
        report=dict(state='passed',model_format=STUDENT_FORMAT,world_size=world,resumed=args.resume,
                    initial_steps=initial_steps,final_steps=saved['steps']['train'],
                    epoch=saved['epoch'],resolution=args.resolution,frames=cfg.scratch.num_frames,
                    teacher_omitted=True,student_backbone_saved=True,optimizer_state_saved=True,
                    checkpoint_bytes=checkpoint.stat().st_size)
        (output/('resume_report.json' if args.resume else 'fresh_report.json')).write_text(json.dumps(report,indent=2)+'\n')
        (output/'resolved_config.yaml').write_text(OmegaConf.to_yaml(cfg,resolve=True))
        print('BOX_TRAINER_VALIDATION '+json.dumps(report),flush=True)
    torch.distributed.destroy_process_group()

if __name__=='__main__':main()
