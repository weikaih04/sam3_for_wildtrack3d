"""Real-clip teacher/backend numerical and student-gradient comparison.

Run on a GPU allocation, separate from timed throughput measurements. Compilation
must also pass a varied eight-GPU training window before production use.
"""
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
from training.model.box_tracking.distillation import MultiplexBoxDistillation, BoxDistillationLoss
from training.utils.data_utils import collate_fn
from training.trainer import CudaConf


def differences(reference, candidate):
    a, b = reference.float(), candidate.float()
    if a.shape != b.shape:
        raise ValueError(f'Comparison shape mismatch: {a.shape}, {b.shape}')
    delta = b-a
    return dict(relative_l2=float(delta.norm()/a.norm().clamp_min(1e-12)),
                max_abs=float(delta.abs().max()), finite=bool(torch.isfinite(b).all()))


def measure(model, batch):
    # The student remains in training mode (including dropout). Every comparison
    # must use identical RNG states; otherwise gradients measure dropout noise.
    torch.manual_seed(1234); random.seed(1234); np.random.seed(1234)
    model.zero_grad(set_to_none=True)
    model.teacher.rng = np.random.default_rng(42)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        outputs = model(batch)
        loss = BoxDistillationLoss()(*outputs[0])['core_loss']
    loss.backward()
    torch.cuda.synchronize()
    frames = outputs[0][0]
    report = {key: torch.cat([o[key].detach().float().flatten().cpu() for o in frames])
              for key in ('boxes', 'teacher_boxes', 'teacher_logits', 'teacher_memory', 'teacher_ptr')}
    report['loss'] = loss.detach().float().reshape(1).cpu()
    report['gradient'] = torch.cat([p.grad.detach().float().flatten().cpu()
                                   for p in model.student.parameters() if p.requires_grad and p.grad is not None])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--mask-checkpoint', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--optimization', choices=('teacher-compile', 'cudnn-heuristic', 'both'),
                        default='teacher-compile')
    args = parser.parse_args()
    torch.set_num_threads(4)
    backend = CudaConf()
    torch.backends.cudnn.benchmark = backend.cudnn_benchmark
    torch.backends.cudnn.deterministic = backend.cudnn_deterministic
    torch.backends.cudnn.allow_tf32 = backend.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = backend.allow_tf32
    torch.manual_seed(123); random.seed(123); np.random.seed(123)
    with initialize_config_module(config_module='training.configs', version_base=None):
        cfg = compose(config_name='sam3_multiplex/sam31_sav_box_distill')
    raw = MP4RawDataset(str(args.root/'train.jsonl'), str(args.root))
    dataset = InitialBoxVOSDataset(instantiate(cfg.vos.train_transforms), False, raw,
                                  RandomUniformSampler(8, 16), 1)
    batches = [collate_fn([dataset[i]], dict_key='all').cuda() for i in range(2)]
    model = MultiplexBoxDistillation(args.mask_checkpoint).cuda().train()
    reference = [measure(model, batch) for batch in batches]
    repeated = measure(model, batches[0])
    eager_repeat = {k: differences(reference[0][k], v) for k, v in repeated.items()}
    print(json.dumps(dict(eager_repeat=eager_repeat)), flush=True)
    if (not all(v['finite'] for v in eager_repeat.values())
            or eager_repeat['boxes']['max_abs'] > 1e-4
            or eager_repeat['gradient']['relative_l2'] > .01):
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(dict(state='invalid_eager_reference',
                                               eager_repeat=eager_repeat), indent=2)+'\n')
        raise RuntimeError('Eager reference is not repeatable; do not attribute differences to compilation')
    if args.optimization in ('cudnn-heuristic', 'both'):
        torch.backends.cudnn.benchmark = False
    if args.optimization in ('teacher-compile', 'both'):
        model._compile_teacher_components()
    # Compilation/autotuning may itself consume RNG. Prime both clip shapes
    # before comparing steady replay with the identically seeded eager run.
    # No optimizer step is taken, so warm-up cannot change student weights.
    for batch in batches:
        measure(model, batch)
    comparisons = []
    # Revisit the first clip after another clip: catches replay/lifetime problems.
    for index in (0, 1, 0):
        candidate = measure(model, batches[index])
        errors = {k: differences(reference[index][k], v) for k, v in candidate.items()}
        passed = all(v['finite'] for v in errors.values())
        passed &= all(errors[k]['relative_l2'] < .02 for k in ('teacher_memory', 'teacher_ptr', 'teacher_logits', 'loss'))
        passed &= errors['gradient']['relative_l2'] < .05
        passed &= errors['boxes']['max_abs'] < .005 and errors['teacher_boxes']['max_abs'] < .02
        comparisons.append(dict(clip=index, objects=int(batches[index].masks.shape[1]),
                                passed=bool(passed), errors=errors))
        print(json.dumps(comparisons[-1]), flush=True)
    result = dict(state='passed' if all(c['passed'] for c in comparisons) else 'failed',
                  optimization=args.optimization,
                  reference_backend=dict(cudnn_benchmark=backend.cudnn_benchmark,
                                         allow_tf32=backend.allow_tf32),
                  scope='Two real 8-frame 672px clips, repeated replay; BF16 teacher outputs and student gradients; no optimizer steps',
                  eager_repeat=eager_repeat,
                  comparisons=comparisons)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    if result['state'] != 'passed':
        raise RuntimeError('Compiled teacher numerical gate failed; inspect report before use')


if __name__ == '__main__':
    main()
