"""Evaluate mask-memory + auxiliary box head with the official baseline protocol.

All systems use the same first-visible object IDs, initial box prompt, native
GT boxes, annotated frames, presence accounting and non-padding rank sharding.
Use --output-kind mask to evaluate this joint model's retained mask branch.
"""
import argparse
import sys
from training.scripts.evaluate_box_tracking import main as evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--official-checkpoint', required=True)
    p.add_argument('--val-root', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--videos', type=int, default=32)
    p.add_argument('--resolution', type=int, default=1008)
    p.add_argument('--max-frames', type=int, default=0)
    p.add_argument('--output-kind', choices=('mask', 'box_head'), default='box_head')
    p.add_argument('--mask-metrics', action='store_true')
    p.add_argument('--workers', type=int, default=0, help='Legacy option; streaming evaluation reads frames directly')
    a = p.parse_args()
    sys.argv = [sys.argv[0], '--joint-checkpoint', a.checkpoint,
                '--mask-checkpoint', a.official_checkpoint,
                '--root', a.val_root, '--output-dir', a.output_dir,
                '--videos', str(a.videos), '--resolution', str(a.resolution),
                '--max-frames', str(a.max_frames), '--joint-output', a.output_kind,
                '--teacher-prompt', 'box']
    if a.mask_metrics:
        sys.argv.append('--mask-metrics')
    evaluate()


if __name__ == '__main__':
    main()
