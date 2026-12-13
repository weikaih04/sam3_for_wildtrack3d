"""Box-supervised native masks: hard mask-to-box output, soft projection loss."""
import fnmatch

import torch
from torch import nn
from torch.nn import functional as F

from training.model.mask_box_joint import MaskBoxMultiplexTrain
from training.model.box_tracking.geometry import masks_to_boxes
from training.loss_fns import MultiStepMultiMasksAndIous


class MaskProjectionTrain(MaskBoxMultiplexTrain):
    """Keep the native mask recurrence and fine-tune its mask output layers.

    The legacy auxiliary MLP remains frozen for strict checkpoint compatibility;
    neither the output boxes nor the projection loss use it.
    """
    def __init__(self, *args, joint_init_checkpoint, **kwargs):
        super().__init__(*args, **kwargs)
        saved = torch.load(joint_init_checkpoint, map_location='cpu', weights_only=False)
        self.load_state_dict(saved['model'], strict=True)
        self.configure_projection_parameters()

    def configure_projection_parameters(self):
        patterns = ('sam_mask_decoder.output_hypernetworks*',
                    'sam_mask_decoder.output_upscaling.*')
        selected = []
        for name, parameter in self.named_parameters():
            enabled = any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)
            parameter.requires_grad_(enabled)
            if enabled:
                selected.append(name)
        if not selected:
            raise ValueError('No native mask output parameters matched')
        return selected

    def _attach_boxes(self, frame_output):
        # Inference output is exactly the existing mask-to-box operation.
        frame_output['pred_boxes'], _ = masks_to_boxes(frame_output['pred_masks_high_res'][:, 0] > 0)
        return frame_output


def box_projection_loss(logits, target_masks):
    """Dice between soft-mask axis projections and the GT bounding intervals.

    GT masks only derive tight visible boxes here; the native mask objective
    separately preserves shape. Empty targets are supervised by native losses.
    """
    if logits.ndim != 4 or logits.shape[1] != 1 or target_masks.ndim != 3 or len(logits) != len(target_masks):
        raise ValueError('Mask logits and targets must align by object')
    logits = logits.float()
    if logits.shape[-2:] != target_masks.shape[-2:]:
        logits = F.interpolate(logits, target_masks.shape[-2:], mode='bilinear', align_corners=False)
    probability = logits[:, 0].sigmoid()
    target_masks = target_masks.to(device=logits.device, dtype=torch.bool)
    valid = target_masks.flatten(1).any(1)
    if not valid.any():
        return logits.sum() * 0
    loss = logits.sum() * 0
    for dim in (-2, -1):
        occupancy = target_masks.any(dim=dim)
        # Fill gaps: the projection of a bounding box is a single interval,
        # even for a disconnected or occluded target mask.
        interval = (occupancy.cumsum(-1) > 0) & (occupancy.flip(-1).cumsum(-1).flip(-1) > 0)
        prediction = probability.amax(dim=dim)[valid]
        target = interval[valid].float()
        intersection = (prediction * target).sum(-1)
        denominator = prediction.sum(-1) + target.sum(-1)
        loss = loss + (1 - (2 * intersection + 1) / (denominator + 1)).mean()
    return loss


class MaskProjectionLoss(nn.Module):
    def __init__(self, projection_weight=1.0, mask_weight_dict=None,
                 box_weight=0., giou_weight=0., focal_gamma_obj_score=0.,
                 focal_alpha_obj_score=-1.):
        super().__init__()
        if box_weight != 0 or giou_weight != 0:
            raise ValueError('Direct coordinate-head losses must be disabled')
        self.projection_weight = float(projection_weight)
        self.mask_loss = MultiStepMultiMasksAndIous(
            weight_dict=mask_weight_dict or {'loss_mask': 20., 'loss_dice': 1., 'loss_iou': 1., 'loss_class': 1.},
            supervise_all_iou=True, iou_use_l1_loss=True, pred_obj_scores=True,
            focal_gamma_obj_score=focal_gamma_obj_score, focal_alpha_obj_score=focal_alpha_obj_score)

    def forward(self, outputs, targets):
        if len(outputs) != len(targets) or len(outputs) < 2:
            raise ValueError('Aligned clips with propagated frames are required')
        losses = dict(self.mask_loss(outputs, targets))
        projection = torch.stack([box_projection_loss(out['pred_masks_high_res'], target)
                                  for out, target in zip(outputs[1:], targets[1:])]).mean()
        losses['loss_box_projection'] = projection
        losses['core_loss'] = losses['core_loss'] + self.projection_weight * projection
        return losses
