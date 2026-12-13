"""Native SAM mask memory with the validated V2 box readout and KD loss.

This adapter deliberately changes the V2 memory source to native masks. It
does not replace SAM tokens, mask decoders, pointers or memory attention.
Historical MaskBoxMultiplexTrain checkpoints retain their original architecture.
"""
from copy import copy

import torch
from torch import nn

from sam3.model.box_ops import box_xyxy_to_cxcywh
from sam3.model.data_misc import NestedTensor
from sam3.model.model_misc import MLP
from training.loss_fns import MultiStepMultiMasksAndIous
from training.model.sam3_multiplex_train import (
    SAM3MultiplexTrain, _SAM2ToSAM3InputAdapter, _split_single_video,
)
from training.model.box_tracking.aligned_modules import (
    predict_reference_boxes, next_reference_boxes,
)
from training.model.box_tracking.checkpoint import ALIGNED_STUDENT_FORMAT
from training.model.box_tracking.distillation import BoxDistillationLoss
from training.model.box_tracking.geometry import masks_to_boxes


REFERENCE_POLICY_KEY = '_box_reference_policy'


def reference_policy_from_state(state):
    """Legacy checkpoints used self-reference; the new policy is explicit."""
    code = state.get(REFERENCE_POLICY_KEY)
    if code is None:
        return 'self'
    if not torch.is_tensor(code) or code.numel() != 1 or int(code.item()) != 1:
        raise ValueError('Unsupported native-mask box reference policy in checkpoint')
    return 'previous_mask'


def _student_state(checkpoint):
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)['model']
    if any(k.startswith('student.') for k in state):
        state = {k[len('student.'):]: v for k, v in state.items() if k.startswith('student.')}
    reference_policy_from_state(state)
    return state


def load_joint_tracking_weights(model, checkpoint):
    """Keep every trained tensor, explicitly set the newly requested policy.

    This is fresh weight initialization, never optimizer/checkpoint resume.
    Strict resume restores the saved policy instead and rejects mismatches.
    """
    state = _student_state(checkpoint)
    supplied = {k:v for k,v in state.items() if k != REFERENCE_POLICY_KEY}
    current = model.state_dict()
    expected = {k:v for k,v in current.items() if k != REFERENCE_POLICY_KEY}
    if set(supplied) != set(expected):
        raise ValueError('Joint initialization must contain all native, V2 head and norm tensors')
    model.load_state_dict({**supplied, **{k:v for k,v in current.items() if k == REFERENCE_POLICY_KEY}}, strict=True)


def load_v2_readout(model, checkpoint):
    """Strictly transfer only the trained V2 head and norm; no box memory."""
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if saved.get('format') != ALIGNED_STUDENT_FORMAT or not saved.get('trained'):
        raise ValueError('A trained detector-reference V2 student export is required')
    arch = saved.get('architecture', {})
    if (arch.get('box_variant') != 'detector_rect_v3'
            or arch.get('image_size') != model.image_size
            or arch.get('multiplex_count') != model.multiplex_count
            or bool(arch.get('clip_boxes', False)) != model.clip_boxes):
        raise ValueError('V2 readout resolution, slots, variant and clipping must match')
    for name in ('box_head', 'box_norm'):
        prefix = 'decoder.' + name + '.'
        state = {k[len(prefix):]: v for k, v in saved['model'].items() if k.startswith(prefix)}
        getattr(model, name).load_state_dict(state, strict=True)


def load_native_mask_weights(model, checkpoint):
    """Load all native weights, rejecting incomplete or unrelated checkpoints."""
    state = _student_state(checkpoint)
    native = {k: v for k, v in model.state_dict().items()
              if not k.startswith(('box_head.', 'box_norm.')) and k != REFERENCE_POLICY_KEY}
    # The retired auxiliary MLP is intentionally excluded, never reused.
    supplied = {k: v for k, v in state.items()
                if not k.startswith(('box_head.', 'box_norm.')) and k != REFERENCE_POLICY_KEY}
    if set(supplied) != set(native):
        raise ValueError('Native mask checkpoint must contain every native tracker tensor')
    model.load_state_dict({**supplied, **{k: v for k, v in model.state_dict().items()
                                        if k.startswith(('box_head.', 'box_norm.')) or k == REFERENCE_POLICY_KEY}}, strict=True)


class V2HeadMaskMemoryTrain(SAM3MultiplexTrain):
    """Existing mask token -> trained V2 readout; only masks write memory."""
    supports_release_checkpoint_merge = False

    def __init__(self, *args, box_checkpoint_path=None, native_checkpoint_path=None,
                 student_checkpoint_path=None, reference_policy='self', clip_boxes=True, **kwargs):
        if reference_policy not in ('self', 'previous_mask'):
            raise ValueError('Reference policy must be self or previous_mask')
        if student_checkpoint_path and (box_checkpoint_path or native_checkpoint_path):
            raise ValueError('Joint initialization cannot also replace native or box weights')
        super().__init__(*args, **kwargs)
        self.reference_policy = reference_policy
        # New-policy checkpoints carry a marker; legacy state_dict layout and
        # inference behavior remain loadable without migration.
        if reference_policy == 'previous_mask':
            self.register_buffer(REFERENCE_POLICY_KEY, torch.tensor(1, dtype=torch.int64))
        self.clip_boxes = bool(clip_boxes)
        self.box_head = MLP(self.hidden_dim, self.hidden_dim, 4, 3)
        self.box_norm = nn.LayerNorm(self.hidden_dim)
        if native_checkpoint_path:
            load_native_mask_weights(self, native_checkpoint_path)
        if box_checkpoint_path:
            load_v2_readout(self, box_checkpoint_path)
        if student_checkpoint_path:
            load_joint_tracking_weights(self, student_checkpoint_path)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        if prefix + REFERENCE_POLICY_KEY in state_dict:
            code = state_dict[prefix + REFERENCE_POLICY_KEY]
            if (not torch.is_tensor(code) or code.numel() != 1 or int(code.item()) != 1
                    or getattr(self, 'reference_policy', 'self') != 'previous_mask'):
                error_msgs.append('Native-mask box reference policy does not match the checkpoint')
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    def attach_reference_boxes(self, out, reference, *, initial=False):
        token = out.get('sam_output_token')
        if token is None or token.ndim != 2:
            raise ValueError('Native decoder must provide one selected mask token per object')
        boxes = predict_reference_boxes(self.box_head, self.box_norm, token, reference)
        if self.clip_boxes:
            boxes = boxes.clamp(0., 1.)
        out['pred_boxes'] = boxes
        out['box_reference'] = reference.detach()
        # V2 writes the supplied prompt, not its first predicted box, as anchor.
        if initial:
            out['next_box_reference'] = reference.detach()
        else:
            present = out['object_score_logits'].squeeze(-1) > self.object_score_logit_threshold
            source = boxes
            if getattr(self, 'reference_policy', 'self') == 'previous_mask':
                # Next frame's token reads this mask's spatial memory. Anchor
                # it to the same predicted geometry, not a separate box track.
                # The current box head never reads the current predicted mask.
                masks = out.get('pred_masks_high_res')
                if (masks is None or masks.ndim != 4 or masks.shape[:2] != (len(boxes), 1)):
                    raise ValueError('Previous-mask references require one selected native mask per object')
                with torch.no_grad():
                    source, valid = masks_to_boxes(masks[:, 0] > 0)
                    present = present & valid
            out['next_box_reference'] = next_reference_boxes(
                source, reference, present, clip_boxes=self.clip_boxes)
        return out

    def track_step(self, **kwargs):
        frame = kwargs['frame_idx']
        if kwargs.get('track_in_reverse', False):
            raise ValueError('The validated V2 reference policy is forward streaming only')
        if kwargs.get('new_object_masks') is not None or kwargs.get('new_object_idxs') is not None:
            raise ValueError('V2 alignment requires first-frame object admission only')
        if frame == 0:
            points = kwargs.get('point_inputs')
            if points is None or kwargs.get('mask_inputs') is not None:
                raise ValueError('V2 alignment requires the initial two-corner box prompt')
            coords, labels = points['point_coords'], points['point_labels']
            if coords.shape[1:] != (2, 2) or not torch.equal(
                    labels, labels.new_tensor([2, 3]).expand_as(labels)):
                raise ValueError('V2 initialization requires exactly two box-corner labels')
            initial_boxes = coords.float().reshape(-1, 4) / self.image_size
            if self.clip_boxes:
                initial_boxes = initial_boxes.clamp(0., 1.)
            reference = box_xyxy_to_cxcywh(initial_boxes).detach()
        else:
            if kwargs.get('point_inputs') is not None or kwargs.get('mask_inputs') is not None:
                raise ValueError('V2 alignment forbids later annotation corrections')
            history = kwargs['output_dict']
            previous = history['non_cond_frame_outputs'].get(frame - 1)
            if previous is None:
                previous = history['cond_frame_outputs'].get(frame - 1)
            if previous is None or 'next_box_reference' not in previous:
                raise ValueError('Missing previous-frame V2 box reference')
            reference = previous['next_box_reference']
        # Native SAM performs mask decoding and memory writing before readout.
        out = super().track_step(**kwargs)
        return self.attach_reference_boxes(out, reference, initial=frame == 0)


def _copy_feature_containers(raw):
    """Independent containers for trainable projections, shared frozen tensors."""
    result = {}
    for name, neck in raw.items():
        if isinstance(neck, dict) and 'backbone_fpn' in neck:
            neck = dict(neck)
            neck['backbone_fpn'] = [copy(x) for x in neck['backbone_fpn']]
            neck['vision_pos_enc'] = list(neck['vision_pos_enc'])
        result[name] = neck
    return result


def exact_box_prompts(features, image_size):
    """Identical first-frame box prompt to V2 KD and streaming evaluation."""
    boxes, visible = masks_to_boxes(features['gt_masks_per_frame'][0][:, 0])
    if not visible.all():
        raise ValueError('Every tracked object must be visible on the initial frame')
    features['point_inputs_per_frame'] = {0: dict(
        point_coords=boxes.reshape(-1, 2, 2) * image_size,
        point_labels=torch.tensor([2, 3], device=boxes.device).expand(len(boxes), -1),
    )}
    features['mask_inputs_per_frame'] = {}
    features['frames_to_add_correction_pt'] = []
    if features['init_cond_frames'] != [0] or features['transition_points']:
        raise ValueError('V2 KD supports one initial prompt and fixed object identities')
    return features


class MaskMemoryV2Distillation(nn.Module):
    """Frozen mask teacher + native mask-memory student with a V2 readout."""
    supports_release_checkpoint_merge = False

    def __init__(self, checkpoint_path, box_checkpoint_path, native_checkpoint_path=None,
                 image_size=1008, multiplex_count=16, num_maskmem=7,
                 clip_boxes=True, use_rope_real=False, reference_policy='self',
                 student_checkpoint_path=None, teacher_checkpoint_path=None):
        super().__init__()
        if not checkpoint_path or (not box_checkpoint_path and not student_checkpoint_path):
            raise ValueError('Official mask teacher and trained V2 readout checkpoints are required')
        options = dict(checkpoint_path=checkpoint_path, image_size=image_size,
                       multiplex_count=multiplex_count, num_maskmem=num_maskmem,
                       use_rope_real=use_rope_real, freeze_image_encoder=True,
                       prob_to_use_pt_input_for_train=1., prob_to_use_box_input_for_train=1.,
                       prob_to_use_pt_input_for_eval=1., prob_to_use_box_input_for_eval=1.,
                       num_frames_to_correct_for_train=1, num_frames_to_correct_for_eval=1,
                       rand_init_cond_frames_for_train=False, rand_init_cond_frames_for_eval=False)
        self.student = V2HeadMaskMemoryTrain(
            **options, box_checkpoint_path=box_checkpoint_path if not student_checkpoint_path else None,
            native_checkpoint_path=native_checkpoint_path if not student_checkpoint_path else None,
            student_checkpoint_path=student_checkpoint_path, reference_policy=reference_policy,
            clip_boxes=clip_boxes)
        self.teacher = SAM3MultiplexTrain(**options).eval().requires_grad_(False)
        # Optional self-distillation from the fitted native mask branch. Keep
        # the original official teacher as the legacy/default control.
        self.teacher_checkpoint_path = teacher_checkpoint_path
        if teacher_checkpoint_path:
            load_native_mask_weights(self.teacher, teacher_checkpoint_path)
        # The backbone is frozen and evaluated once. Verify any optional native
        # initialization did not replace it before sharing its storage.
        student_backbone = self.student.backbone.state_dict()
        for key, value in self.teacher.backbone.state_dict().items():
            if not torch.equal(value, student_backbone[key]):
                raise ValueError('Native initialization changed the frozen teacher backbone')
        self.teacher.backbone = self.student.backbone

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    def forward(self, batch):
        results = []
        for video_idx in range(batch.num_videos):
            video = batch if batch.num_videos == 1 else _split_single_video(batch, video_idx)
            with torch.no_grad():
                raw = self.teacher.backbone.forward_image(
                    NestedTensor(video.flat_img_batch, None), need_sam3_out=False,
                    need_interactive_out=True, need_propagation_out=True)
                teacher_features = _copy_feature_containers(raw)
                self.teacher._apply_high_res_feature_projections(teacher_features)
                adapted = _SAM2ToSAM3InputAdapter(video)
                teacher_features = exact_box_prompts(
                    self.teacher.prepare_prompt_inputs(teacher_features, adapted), self.teacher.image_size)
                teacher_outputs = self.teacher.forward_tracking(teacher_features, adapted, return_dict=True)
            # Keep teacher's exact object order, prompts and slot assignments.
            features = dict(teacher_features)
            student_features = _copy_feature_containers(raw)
            self.student._apply_high_res_feature_projections(student_features)
            features.update(student_features)
            mux = teacher_outputs['multiplex_state']
            native = self.student.forward_tracking(features, adapted, return_dict=True, multiplex_state=mux)
            teacher_frames = {**teacher_outputs['cond_frame_outputs'], **teacher_outputs['non_cond_frame_outputs']}
            native_frames = {**native['cond_frame_outputs'], **native['non_cond_frame_outputs']}
            outputs = []
            for t in range(video.masks.shape[0]):
                out, teacher = native_frames[t], teacher_frames[t]
                boxes, valid = masks_to_boxes(teacher['pred_masks_high_res'][:, 0] > 0)
                logits = teacher['object_score_logits'].detach()
                out.update(boxes=out['pred_boxes'], memory=out['maskmem_features'],
                           teacher_boxes=boxes.detach(), teacher_valid=valid & (logits.squeeze(-1) > 0),
                           teacher_logits=logits, teacher_memory=teacher['maskmem_features'].detach(),
                           teacher_ptr=teacher['obj_ptr'].detach(),
                           slot_valid=mux.mux(boxes.new_ones(len(boxes), 1)).squeeze(-1))
                outputs.append(out)
            targets = [x.segments for x in adapted.find_targets]
            results.append((outputs, targets))
        return results


class NativeMaskV2Loss(nn.Module):
    """Reuse the full V2 KD loss; retain SAM mask/dice/quality supervision."""
    def __init__(self, gt_box_weight=5., kd_box_weight=5., giou_weight=2.,
                 presence_weight=1., kd_presence_weight=1., memory_weight=1.,
                 pointer_weight=.1, initial_memory_weight=2.):
        super().__init__()
        self.v2_loss = BoxDistillationLoss(
            gt_box_weight, kd_box_weight, giou_weight, presence_weight,
            kd_presence_weight, memory_weight, pointer_weight, initial_memory_weight)
        # Presence is already supervised by V2's GT/KD BCE. Do not count it twice.
        self.mask_loss = MultiStepMultiMasksAndIous(
            weight_dict={'loss_mask': 20., 'loss_dice': 1., 'loss_iou': 1., 'loss_class': 0.},
            supervise_all_iou=True, iou_use_l1_loss=True, pred_obj_scores=True)

    def forward(self, outputs, targets):
        if len(outputs) != len(targets) or len(outputs) < 2:
            raise ValueError('V2 KD requires aligned clips with at least two frames')
        objects = targets[0].shape[0]
        for out, target in zip(outputs, targets):
            if (target.shape[0] != objects or out['boxes'].shape != (objects, 4)
                    or out['teacher_boxes'].shape != (objects, 4)
                    or out['obj_ptr'].shape != out['teacher_ptr'].shape):
                raise ValueError('V2 teacher/student frame and object identities must align exactly')
        mask = self.mask_loss(outputs, targets)
        v2 = self.v2_loss(outputs, targets)
        return {**mask, **v2, 'core_loss': mask['core_loss'] + v2['core_loss']}
