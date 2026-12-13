"""Stage-1 joint mask tracker with an auxiliary box projection head.

The official SAM3.1 mask decoder and mask-memory path remain unchanged.  The
selected mask/object token is projected to a normalized xyxy box and trained
from boxes derived from the same mask targets.  Box predictions never write memory. Later stages retain this mask path.
"""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from sam3.model.model_misc import MLP
from training.model.sam3_multiplex_train import SAM3MultiplexTrain
from training.model.box_tracking.geometry import aligned_giou, masks_to_boxes
from training.loss_fns import MultiStepMultiMasksAndIous


class MaskBoxMultiplexTrain(SAM3MultiplexTrain):
    """Official mask/memory tracker plus a box head on the selected mask token."""

    # The release predictor cannot represent the auxiliary head. The native
    # trainer checkpoint is the complete, strictly reloadable joint model.
    supports_release_checkpoint_merge = False

    def __init__(self, *args, box_head_weight=5.0, box_giou_weight=2.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.box_head = MLP(self.hidden_dim, self.hidden_dim, 4, 3)
        self.box_head_weight = float(box_head_weight)
        self.box_giou_weight = float(box_giou_weight)

    def _attach_boxes(self, frame_output):
        token = frame_output.get("sam_output_token")
        if token is None:
            return frame_output
        if token.ndim != 2:
            raise ValueError(f"Expected [objects, hidden] mask tokens, got {tuple(token.shape)}")
        raw = self.box_head(token.float()).sigmoid()
        lo = raw[..., :2]
        hi = lo + (1.0 - lo) * raw[..., 2:]
        frame_output["pred_boxes"] = torch.cat((lo, hi), dim=-1)
        return frame_output

    def forward_tracking(self, *args, **kwargs):
        outputs = super().forward_tracking(*args, **kwargs)
        if kwargs.get("return_dict", False):
            for group in ("cond_frame_outputs", "non_cond_frame_outputs"):
                for frame_output in outputs[group].values():
                    self._attach_boxes(frame_output)
        else:
            for frame_output in outputs:
                self._attach_boxes(frame_output)
        return outputs


class MaskBoxMultiTaskLoss(nn.Module):
    """Official mask loss plus supervised normalized box regression."""

    def __init__(self, mask_weight_dict=None, box_weight=5.0, giou_weight=2.0,
                 focal_gamma_obj_score=0.0, focal_alpha_obj_score=-1.0):
        super().__init__()
        self.mask_loss = MultiStepMultiMasksAndIous(
            weight_dict=mask_weight_dict or {
                "loss_mask": 20.0, "loss_dice": 1.0, "loss_iou": 1.0, "loss_class": 1.0,
            },
            supervise_all_iou=True,
            iou_use_l1_loss=True,
            pred_obj_scores=True,
            focal_gamma_obj_score=focal_gamma_obj_score,
            focal_alpha_obj_score=focal_alpha_obj_score,
        )
        self.box_weight = float(box_weight)
        self.giou_weight = float(giou_weight)

    def forward(self, outputs, targets):
        if len(outputs) != len(targets):
            raise ValueError('Frame outputs and targets must align')
        mask_losses = self.mask_loss(outputs, targets)
        zero = mask_losses["core_loss"] * 0.0
        box_l1 = zero
        box_giou = zero
        count = 0
        # The first frame is a prompt/conditioning frame.  Supervise boxes on
        # propagated frames so this head learns tracking rather than copying
        # the input prompt.
        for frame_output, target in zip(outputs[1:], targets[1:]):
            pred = frame_output.get("pred_boxes")
            if pred is None:
                continue
            gt, valid = masks_to_boxes(target)
            if pred.shape != gt.shape:
                raise ValueError('Object predictions and targets must align exactly')
            valid = valid.to(device=pred.device)
            if not bool(valid.any()):
                continue
            gt = gt.to(device=pred.device, dtype=pred.dtype)
            l1 = (pred.float() - gt.float()).abs().sum(-1)
            giou = 1.0 - aligned_giou(pred.float(), gt.float())
            box_l1 = box_l1 + l1[valid].mean()
            box_giou = box_giou + giou[valid].mean()
            count += 1
        if count:
            box_l1 = box_l1 / count
            box_giou = box_giou / count
        losses = dict(mask_losses)
        losses["loss_box"] = box_l1
        losses["loss_box_giou"] = box_giou
        losses["core_loss"] = mask_losses["core_loss"] + self.box_weight * box_l1 + self.giou_weight * box_giou
        return losses
