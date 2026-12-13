"""Reproducible actual-Trainer box experiments with optional synchronized timing.

Run with torchrun in a Slurm allocation. Default config semantics are retained;
explicit overrides and the exact manifest are saved beside the checkpoint.
"""
import argparse
import hashlib
import gc
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_module
from hydra.utils import instantiate
from omegaconf import OmegaConf
from training.trainer import Trainer
from training.utils.train_utils import register_omegaconf_resolvers


from training.utils.checkpoint_control import PauseAtCheckpoint


class ExperimentTrainer(Trainer):
    """Bound long jobs only at completed official checkpoint boundaries."""
    def __init__(self, **kwargs):
        self.run_deadline = None
        self.stop_after_phases = 0
        self.saved_phases = 0
        self.last_saved_epoch = None
        super().__init__(**kwargs)

    def save_checkpoint(self, epoch, checkpoint_names=None):
        super().save_checkpoint(epoch, checkpoint_names)
        torch.distributed.barrier()
        self.last_saved_epoch = int(epoch)
        self.saved_phases += 1
        stop = bool((self.run_deadline and time.perf_counter() >= self.run_deadline)
                    or (self.stop_after_phases and self.saved_phases >= self.stop_after_phases))
        # Every rank exits at the same saved boundary, even if their clocks differ.
        decision = torch.tensor(int(stop), device=self.device)
        torch.distributed.all_reduce(decision, op=torch.distributed.ReduceOp.MAX)
        if decision.item() and int(epoch) < self.max_epochs:
            raise PauseAtCheckpoint()


class TimedTrainer(ExperimentTrainer):
    def __init__(self, **kwargs):
        self.timing_rows = []
        self.trace_profiler = None
        self.previous_step_start = None
        super().__init__(**kwargs)

    def _run_step(self, batch, *args, **kwargs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        interval = None if self.previous_step_start is None else start-self.previous_step_start
        self.previous_step_start = start
        super()._run_step(batch, *args, **kwargs)
        torch.cuda.synchronize()
        self.timing_rows.append(dict(start_time=start,forward_backward_seconds=time.perf_counter()-start,
                                     step_interval_seconds=interval,
                                     images=int(batch.flat_img_batch.shape[0]),
                                     object_frames=int(batch.masks.shape[0]*batch.masks.shape[1]),
                                     peak_bytes=torch.cuda.max_memory_allocated(),
                                     core_loss=float(next(iter(args[1].values())).val)))
        if self.trace_profiler is not None:self.trace_profiler.step()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--mask-checkpoint',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--manifest',type=Path)
    p.add_argument('--videos',type=int,default=640,help='First N training records; 0 uses full manifest')
    p.add_argument('--epochs',type=int,default=1)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--warmup-steps',type=int,default=20)
    p.add_argument('--profile',action='store_true')
    p.add_argument('--max-run-seconds',type=int,default=0,help='Pause at next saved phase boundary after this duration')
    p.add_argument('--stop-after-phases',type=int,default=0)
    p.add_argument('--trace',action='store_true',help='Diagnostic rank-0 operator trace; do not use its timing as throughput')
    p.add_argument('--config',default='sam31_sav_box_distill')
    p.add_argument('--override',action='append',default=[])
    a=p.parse_args()
    rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE'])
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']));torch.set_num_threads(4)
    out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    root=a.root.resolve()
    register_omegaconf_resolvers()
    with initialize_config_module(config_module='training.configs',version_base=None):
        cfg=compose(config_name=f'sam3_multiplex/{a.config}',overrides=a.override)
    source=(a.manifest or root/'train.jsonl').resolve()
    manifest=source
    if a.videos:
        with source.open() as f:rows=[next(f) for _ in range(a.videos)]
        manifest=out/'train_manifest.jsonl'
        if rank==0:manifest.write_text(''.join(rows))
    cfg.dataset.root=str(root);cfg.dataset.manifest=str(manifest);cfg.dataset.multiplier=1
    cfg.paths.checkpoint=str(a.mask_checkpoint.resolve());cfg.paths.log_dir=str(out)
    cfg.scratch.num_train_workers=a.workers;cfg.scratch.num_epochs=a.epochs
    # WORLD_SIZE is the global process count for multi-node torchrun. Keep the
    # launcher metadata truthful instead of recording all 16 ranks as local
    # GPUs on a two-node run.
    local_world = int(os.environ.get('LOCAL_WORLD_SIZE', world))
    cfg.launcher.gpus_per_node = local_world
    cfg.launcher.num_nodes = max(1, world // local_world)
    cfg.trainer.logging.log_freq=10
    # The profiling subclass changes timing only, not the Trainer's optimizer loop.
    cfg.trainer._target_=('training.scripts.train_box_experiment.TimedTrainer' if a.profile or a.trace
                          else 'training.scripts.train_box_experiment.ExperimentTrainer')
    trainer=instantiate(cfg.trainer,_recursive_=False)
    if rank==0:
        net=trainer.model.module if hasattr(trainer.model,'module') else trainer.model
        optimizer_names={id(p):name for name,p in net.named_parameters()}
        (out/'resolved_config.yaml').write_text(OmegaConf.to_yaml(cfg,resolve=True))
        (out/'contract.json').write_text(json.dumps(dict(world_size=world,gpu=torch.cuda.get_device_name(),
            source_sha256={str(p.relative_to(Path(__file__).resolve().parents[2])):hashlib.sha256(p.read_bytes()).hexdigest()
                for p in [Path(__file__).resolve(),
                          Path(__file__).resolve().parents[1]/'model/mask_box_joint.py',
                          Path(__file__).resolve().parents[1]/'model/mask_memory_v2.py',
                          Path(__file__).resolve().parents[1]/'model/mask_projection.py',
                          Path(__file__).resolve().parents[1]/'dataset/build_sav_mixed_manifest.py',
                          Path(__file__).resolve().parents[1]/'dataset/vos_raw_dataset.py',
                          Path(__file__).resolve().parents[2]/'sam3/model/video_tracking_multiplex.py',
                          *sorted((Path(__file__).resolve().parents[1]/'model/box_tracking').glob('*.py'))]},
            revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=Path(__file__).resolve().parents[2],text=True).strip(),
            args=vars(a)|{'root':str(root),'mask_checkpoint':str(a.mask_checkpoint),'output_dir':str(out),'manifest':str(manifest)},
            manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
            video_decode_threads=os.environ.get('SAM31_VIDEO_DECODE_THREADS','0'),
            cuda_backend=dict(cudnn_benchmark=torch.backends.cudnn.benchmark,
                cudnn_deterministic=torch.backends.cudnn.deterministic,
                cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32),
            precision='bfloat16 autocast',compile=dict(image_encoder=bool(cfg.trainer.model.get('compile_image_encoder',False)),
                         teacher_components=bool(cfg.trainer.model.get('compile_teacher_components',False))),trainable_parameters=sum(p.numel() for p in trainer.model.parameters() if p.requires_grad),
            trainable_parameter_names=[n for n,p in trainer.model.named_parameters() if p.requires_grad],
            optimizer_groups_at_start=[dict(lr=group['lr'],weight_decay=group['weight_decay'],
                parameter_names=[optimizer_names[id(p)] for p in group['params']])
                for group in trainer.optim.optimizer.param_groups],
            scope=('native mask tracker with differentiable box projection loss; mask memory retained; hard mask-to-box output'
                   if cfg.trainer.model._target_.endswith('MaskProjectionTrain') else
                   'native mask-memory student with trained V2 readout and full V2 KD loss'
                   if cfg.trainer.model._target_.endswith('MaskMemoryV2Distillation') else
                   'official mask tracker with auxiliary token-to-box head; mask memory retained'
                   if cfg.trainer.model._target_.endswith('MaskBoxMultiplexTrain') else
                   'frozen mask teacher and mask-free box student distillation'),
            timing='synchronized forward+backward; start-to-start includes optimizer/data/logging; whole run includes checkpoints'),indent=2)+'\n')
    if rank==0 and trainer.epoch==0:
        net=trainer.model.module if hasattr(trainer.model,'module') else trainer.model
        # Box-only experiments expose ``net.student``.  Stage 1 keeps the
        # official mask-memory model and adds ``box_head`` directly, so save
        # its full initial state without assuming the box-only wrapper API.
        if hasattr(net, 'student'):
            if net.__class__.__name__ == 'MaskMemoryV2Distillation':
                torch.save({'format': 'native_mask_v2', 'model': net.student.state_dict()},
                           out/'initial_stage1.pt')
            else:
                from training.model.box_tracking.checkpoint import export_student
                export_student(net.student,out/'initial_student.pt')
        else:
            torch.save({'format':'stage1_mask_box_joint', 'model':net.state_dict()},
                       out/'initial_stage1.pt')
    torch.distributed.barrier()
    gc_events=[];gc_starts={}
    def record_gc(phase,info):
        generation=info['generation']
        if phase=='start':gc_starts[generation]=time.perf_counter()
        elif generation in gc_starts:
            gc_events.append(dict(generation=generation,start_time=gc_starts.pop(generation),end_time=time.perf_counter()))
    if a.profile:gc.callbacks.append(record_gc)
    if a.trace and rank==0:
        def save_trace(prof):
            prof.export_chrome_trace(str(out/'trace.json'))
            (out/'operators_cuda.txt').write_text(prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=40))
            (out/'operators_cpu.txt').write_text(prof.key_averages().table(sort_by='self_cpu_time_total',row_limit=40))
        trainer.trace_profiler=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
            schedule=torch.profiler.schedule(wait=20,warmup=1,active=3,repeat=1),on_trace_ready=save_trace)
        trainer.trace_profiler.start()
    torch.cuda.synchronize();start=time.perf_counter()
    trainer.run_deadline=start+a.max_run_seconds if a.max_run_seconds else None
    trainer.stop_after_phases=a.stop_after_phases
    paused=False
    try:
        trainer.run()
    except PauseAtCheckpoint:
        paused=True
    torch.cuda.synchronize();elapsed=time.perf_counter()-start
    if a.trace and rank==0:trainer.trace_profiler.stop()
    if rank==0:
        status=dict(state='paused_at_checkpoint' if paused else 'completed',
                    saved_phase=trainer.last_saved_epoch,planned_phases=trainer.max_epochs,
                    optimizer_steps=trainer.steps['train'],elapsed_seconds=elapsed)
        tmp=out/'run_status.tmp';tmp.write_text(json.dumps(status,indent=2)+'\n');tmp.replace(out/'run_status.json')
        print('BOX_RUN_STATUS '+json.dumps(status),flush=True)
    if a.profile:
        payload=dict(rank=rank,elapsed=elapsed,gc_events=gc_events,peak_bytes=torch.cuda.max_memory_allocated(),rows=trainer.timing_rows)
        gathered=[None]*world
        torch.distributed.all_gather_object(gathered,payload)
        if rank==0:
            (out/'timing_ranks.json').write_text(json.dumps(gathered,indent=2)+'\n')
            from training.utils.box_timing import summarize_timing
            summary=summarize_timing(gathered,a.warmup_steps,cfg.scratch.resolution)
            (out/'timing_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print('BOX_TIMING '+json.dumps(summary),flush=True)
    if a.profile:gc.callbacks.remove(record_gc)
    torch.distributed.destroy_process_group()


if __name__=='__main__':main()
