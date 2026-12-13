"""Real 1008 same-state core parity; NOT independent checkpoint-loader proof.

Runs two first-frame-only prompting cases over one real SA-V validation clip.
The official demo and training wrapper receive exactly the same mapped state,
preprocessing and deterministic multiplex slots. No future GT is supplied.
Run only on an allocated GPU; model construction first takes place on CPU.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from sam3.model_builder import build_sam3_multiplex_video_model
from training.model.sam3_multiplex_train import SAM3MultiplexTrain
from training.model.box_tracking.mask_baseline import MaskToBoxBaseline
from training.model.box_tracking.geometry import masks_to_boxes


def tensors(value, prefix=''):
    if torch.is_tensor(value):
        yield prefix, value.detach().cpu()
    elif isinstance(value, dict):
        for key, item in sorted(value.items()):
            yield from tensors(item, f'{prefix}/{key}')
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from tensors(item, f'{prefix}/{index}')
    elif hasattr(value, 'tensors'):
        yield from tensors(value.tensors, prefix+'/tensors')


def load_clip(root, video, count):
    gtroot = root/'Annotations_6fps'
    names = [video] if video else sorted(p.name for p in gtroot.iterdir() if p.is_dir())
    for name in names:
        objects = sorted(p for p in (gtroot/name).iterdir() if p.is_dir())
        frames = sorted({p.name for obj in objects for p in obj.glob('*.png')})
        if len(frames) < count:
            continue
        masks, ids = [], []
        for obj in objects:
            path = obj/frames[0]
            if path.exists():
                with Image.open(path) as image:
                    mask = torch.from_numpy(np.array(image, copy=True)>0)
                if mask.any():
                    masks.append(mask)
                    ids.append(obj.name)
        if len(ids) < 2:
            continue
        if len(ids) > 16:
            raise ValueError('This bounded parity check supports at most 16 initial objects')
        images = []
        for frame in frames[:count]:
            path = root/'JPEGImages_24fps'/name/(Path(frame).stem+'.jpg')
            with Image.open(path) as image:
                array = np.array(image.convert('RGB').resize((1008,1008), Image.Resampling.BILINEAR), copy=True)
            images.append(torch.from_numpy(array).permute(2,0,1).float().unsqueeze(0)/127.5-1)
        masks = torch.stack(masks)
        boxes, valid = masks_to_boxes(masks)
        assert valid.all()
        return name, ids, frames[:count], images, masks, boxes
    raise ValueError('No qualifying multiobject validation clip with sufficient frames')


def make_runner(model, prompt):
    # Inject a constructed model into the unchanged low-level baseline runner.
    runner = MaskToBoxBaseline.__new__(MaskToBoxBaseline)
    runner.teacher, runner.prompt, runner.image_size = model, prompt, 1008
    runner.output_kind = 'mask'
    return runner


def capture_step(runner, state, image, boxes, masks):
    captured = {}
    model = runner.teacher
    original = model._prepare_backbone_features_per_frame

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        captured.update(dict(tensors(result, 'backbone')))
        return result

    model._prepare_backbone_features_per_frame = capture
    first = state.frame_idx == 0
    frame = state.frame_idx
    try:
        result = runner.step(image, state, initial_boxes=boxes if first else None,
                             initial_masks=masks if first and runner.prompt == 'mask' else None)
    finally:
        del model._prepare_backbone_features_per_frame
    output = state.outputs['cond_frame_outputs' if first else 'non_cond_frame_outputs'][frame]
    for key in ('pred_masks', 'pred_masks_high_res', 'object_score_logits',
                'maskmem_features', 'maskmem_pos_enc', 'obj_ptr'):
        if key not in output or output[key] is None:
            raise AssertionError(f'Missing required tracking output {key}')
        captured.update(dict(tensors(output[key], 'tracking/'+key)))
    captured.update(dict(tensors(result, 'derived')))
    return captured


def compare(left, right, atol, rtol):
    if left.keys() != right.keys():
        raise AssertionError('Output tensor topology differs')
    report = {}
    for name, a in left.items():
        b = right[name]
        if a.shape != b.shape or a.dtype != b.dtype:
            raise AssertionError(f'{name}: shape/dtype mismatch')
        difference = (a.float()-b.float()).abs()
        passed = bool(torch.isfinite(a).all() and torch.isfinite(b).all()
                      and torch.allclose(a,b,atol=atol,rtol=rtol))
        report[name] = dict(shape=list(a.shape), dtype=str(a.dtype), passed=passed,
                            max_abs=float(difference.max()) if a.numel() else 0.,
                            mean_abs=float(difference.mean()) if a.numel() else 0.)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--video',default=None)
    parser.add_argument('--frames',type=int,default=8)
    parser.add_argument('--atol',type=float,default=.02)
    parser.add_argument('--rtol',type=float,default=.02)
    args = parser.parse_args()
    if not 2 <= args.frames <= 16:
        parser.error('--frames must be between 2 and 16 for this bounded check')
    if args.atol < 0 or args.rtol < 0:
        parser.error('Tolerances must be nonnegative')
    torch.set_num_threads(4)
    torch.manual_seed(20260914)
    np.random.seed(20260914)
    torch.backends.cudnn.benchmark = False
    name, ids, frames, images, masks, boxes = load_clip(args.root,args.video,args.frames)
    report = dict(passed=False, scope='same-state 1008 backbone + track_step core parity; not independent checkpoint-loader, trainer, optimizer, or preprocessing-pipeline parity',
                  checkpoint=str(args.checkpoint.resolve()), video=name, object_ids=ids,
                  frames=frames, image_size=1008, feature_grid=[72,72], memory_interpolation=[1152,1152],
                  precision='FP32 weights with CUDA BF16 autocast', atol=args.atol, rtol=args.rtol,
                  initial_prompts=['box','mask'], later_gt=False, correction_frames=[],
                  preprocessing='PIL bilinear RGB square resize1008; pixel/127.5-1',
                  slot_assignment='random=False; equal initialized object order', cases={})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    try:
        wrapper = SAM3MultiplexTrain(checkpoint_path=str(args.checkpoint),image_size=1008,
                                    freeze_image_encoder=True).eval().requires_grad_(False)
        official = build_sam3_multiplex_video_model(load_from_HF=False,device='cpu',compile=False)
        mapping = official.load_state_dict(wrapper.state_dict(),strict=True)
        official.eval().requires_grad_(False)
        report['model_classes'] = dict(wrapper=type(wrapper).__module__+'.'+type(wrapper).__name__,
                                       official=type(official).__module__+'.'+type(official).__name__)
        official_state = official.state_dict()
        report['checkpoint_mapping'] = dict(source='SAM3MultiplexTrain loader: tracker.model.* stripped, detector.backbone.* fallback',
            official_source='strict copy of wrapper mapped state; NOT a second independent checkpoint load',
            tensors=len(wrapper.state_dict()),missing=list(mapping.missing_keys),unexpected=list(mapping.unexpected_keys),
            all_state_tensors_equal=all(torch.equal(value,official_state[key]) for key,value in wrapper.state_dict().items()))
        del official_state
        wrapper.cuda(); official.cuda()
        masks, boxes = masks.cuda(), boxes.cuda()
        with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
            for prompt in ('box','mask'):
                runners = [make_runner(model,prompt) for model in (wrapper,official)]
                states = [runner.new_state(len(ids),'cuda',len(images)) for runner in runners]
                results = []
                report['cases'][prompt] = results
                for frame_index,image in enumerate(images):
                    image = image.cuda()
                    left = capture_step(runners[0],states[0],image,boxes,masks)
                    right = capture_step(runners[1],states[1],image,boxes,masks)
                    measurements = compare(left,right,args.atol,args.rtol)
                    passed = all(item['passed'] for item in measurements.values())
                    results.append(dict(frame=frames[frame_index],passed=passed,tensors=measurements))
                    print(json.dumps(dict(prompt=prompt,frame=frames[frame_index],passed=passed,
                        max_abs=max(item['max_abs'] for item in measurements.values()))),flush=True)
                    del left,right
                    if not passed:
                        failed = [key for key,value in measurements.items() if not value['passed']]
                        raise AssertionError(f'Core numerical parity failed: {failed}')
                del states,runners
        report['passed'] = True
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=True,output=str(args.output))),flush=True)


if __name__ == '__main__':
    main()
