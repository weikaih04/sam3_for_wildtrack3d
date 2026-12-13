"""Initialize or export a standalone mask-free student from a training checkpoint."""
import argparse
from pathlib import Path
import torch
from training.model.box_tracking.distillation import MultiplexBoxDistillation
from training.model.box_tracking.checkpoint import export_student


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mask-checkpoint',required=True)
    p.add_argument('--training-checkpoint')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--image-size',type=int,default=672)
    p.add_argument('--multiplex-count',type=int,default=16)
    p.add_argument('--num-maskmem',type=int,default=7)
    p.add_argument('--use-rope-real',action='store_true')
    p.add_argument('--box-variant',choices=('legacy_v2','detector_rect_v3'),default='legacy_v2')
    p.add_argument('--clip-boxes',action='store_true',
                   help='Clip normalized xyxy predictions before recurrent memory writes')
    args=p.parse_args();torch.set_num_threads(4)
    model=MultiplexBoxDistillation(checkpoint_path=args.mask_checkpoint,image_size=args.image_size,
                                   multiplex_count=args.multiplex_count,num_maskmem=args.num_maskmem,
                                   use_rope_real=args.use_rope_real,
                                   clip_boxes=args.clip_boxes,
                                   **({"box_variant":args.box_variant} if args.box_variant!="legacy_v2" else {}))
    if args.training_checkpoint:
        checkpoint=torch.load(args.training_checkpoint,map_location='cpu',weights_only=True)
        state=checkpoint['model']
        student={k.removeprefix('student.'):v for k,v in state.items() if k.startswith('student.')}
        if not student:raise ValueError('No student parameters in training checkpoint')
        model.student.load_state_dict(student,strict=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    export_student(model.student,args.output,trained=bool(args.training_checkpoint))
    print(f'Student exported: {args.output}; trained={bool(args.training_checkpoint)}',flush=True)

if __name__=='__main__':main()
