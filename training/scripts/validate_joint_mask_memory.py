"""Compare independently loaded initial joint and baseline mask trajectories."""
import argparse
import json
from pathlib import Path
import torch
from training.model.box_tracking.mask_baseline import MaskToBoxBaseline
from training.scripts.validate_multiplex_official_parity import load_clip, capture_step, compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--official', required=True)
    parser.add_argument('--joint', required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    name, ids, frames, images, masks, boxes = load_clip(args.root, None, 4)
    baseline = MaskToBoxBaseline(args.official, image_size=1008)
    joint = MaskToBoxBaseline(args.official, image_size=1008, joint_checkpoint=args.joint)
    shared = baseline.teacher.state_dict()
    actual = joint.teacher.state_dict()
    assert all(torch.equal(value, actual[key]) for key, value in shared.items()), 'Initial shared weights differ'
    report = dict(video=name, frames=frames, official=args.official, joint=args.joint,
                  scope='Initial joint vs baseline wrapper, shared weights and four-frame mask-memory recurrence',
                  shared_weights_equal=True, cases={}, passed=False)
    masks, boxes = masks.cuda(), boxes.cuda()
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for prompt in ('box', 'mask'):
            baseline.prompt = joint.prompt = prompt
            states = [runner.new_state(len(ids), 'cuda', len(images)) for runner in (baseline, joint)]
            results = []
            for frame, image in zip(frames, images):
                left = capture_step(baseline, states[0], image.cuda(), boxes, masks)
                right = capture_step(joint, states[1], image.cuda(), boxes, masks)
                # Exercise the auxiliary output and perturb its weights. Neither
                # operation may affect the next frame's masks or encoded memory.
                group = 'cond_frame_outputs' if states[1].frame_idx == 1 else 'non_cond_frame_outputs'
                joint.teacher._attach_boxes(states[1].outputs[group][states[1].frame_idx - 1])
                for parameter in joint.teacher.box_head.parameters():
                    parameter.add_(0.1)
                measurements = compare(left, right, 0., 0.)
                results.append(dict(frame=frame, passed=all(v['passed'] for v in measurements.values()), tensors=measurements))
                print(prompt, frame, results[-1]['passed'], flush=True)
            report['cases'][prompt] = results
    report['passed'] = all(row['passed'] for rows in report['cases'].values() for row in rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    assert report['passed'], 'Joint mask-memory trajectory differs'


if __name__ == '__main__':
    main()
