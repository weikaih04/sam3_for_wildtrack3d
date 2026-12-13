"""Bounded diagnostic entry point; records native loss inputs without changing them."""
import json
import os
from pathlib import Path
import torch
from training.model.mask_box_joint import MaskBoxMultiTaskLoss
from training.scripts.train_box_experiment import main


original = MaskBoxMultiTaskLoss.forward
step = 0


def audited(self, outputs, targets):
    global step
    result = original(self, outputs, targets)
    frames = []
    with torch.no_grad():
        for output, target in zip(outputs, targets):
            scores = torch.cat([x.detach().float().reshape(-1) for x in output['multistep_pred_ious']])
            frames.append(dict(objects=len(target), visible=int(target.flatten(1).any(1).sum()),
                               refinement_steps=len(output['multistep_pred_ious']),
                               iou_min=float(scores.min()), iou_max=float(scores.max()),
                               iou_mean=float(scores.mean())))
    directory = Path(os.environ['JOINT_LOSS_AUDIT_DIR'])
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ('rank' + os.environ['RANK'] + '.jsonl')).open('a') as handle:
        handle.write(json.dumps(dict(step=step, frames=frames,
                                    losses={k: float(v.detach()) if torch.is_tensor(v) else v for k, v in result.items()})) + '\n')
    step += 1
    return result


if __name__ == '__main__':
    MaskBoxMultiTaskLoss.forward = audited
    main()
