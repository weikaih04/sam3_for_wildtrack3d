"""Frozen SAM 3.1 mask teacher, autonomous box student, existing trainer contract."""
import torch
from torch import nn
from torch.nn import functional as F

from sam3.model.data_misc import NestedTensor
from training.model.sam3_multiplex_train import (
    SAM3MultiplexTrain, _SAM2ToSAM3InputAdapter, _split_single_video,
)
from .tracker import MultiplexBoxTracker
from .geometry import masks_to_boxes, aligned_giou


class MultiplexBoxDistillation(nn.Module):
    def __init__(self, checkpoint_path, image_size=672, multiplex_count=16,
                 num_maskmem=7, memory_source='predicted', use_rope_real=False,
                 student_checkpoint_path=None, compile_image_encoder=False,
                 compile_teacher_components=False, box_variant="legacy_v2",
                 clip_boxes=False, distill_prompt='mask'):
        super().__init__()
        if not checkpoint_path:
            raise ValueError('A pretrained mask tracker checkpoint is required for distillation')
        if memory_source not in ('predicted', 'teacher'):
            raise ValueError('memory_source must be predicted or teacher')
        if distill_prompt not in ('mask', 'box'):
            raise ValueError("distill_prompt must be 'mask' or 'box'")
        self.memory_source = memory_source
        self.distill_prompt = distill_prompt
        # The public box-prompt baseline uses the two exact xyxy corners as
        # positive/negative box points. Use the same prompt family for the
        # teacher; the default mask mode preserves the original recipe.
        prompt_kwargs = dict(
            prob_to_use_pt_input_for_train=1.0 if distill_prompt == 'box' else 0.0,
            prob_to_use_box_input_for_train=1.0 if distill_prompt == 'box' else 0.0,
            prob_to_use_pt_input_for_eval=1.0 if distill_prompt == 'box' else 0.0,
            prob_to_use_box_input_for_eval=1.0 if distill_prompt == 'box' else 0.0,
        )
        self.teacher = SAM3MultiplexTrain(
            checkpoint_path=checkpoint_path, image_size=image_size,
            multiplex_count=multiplex_count, num_maskmem=num_maskmem,
            freeze_image_encoder=True, use_rope_real=use_rope_real,
            compile_image_encoder=compile_image_encoder,
            **prompt_kwargs,
            # Only the first frame is prompted; no later ground-truth corrections.
            num_frames_to_correct_for_train=1, num_frames_to_correct_for_eval=1,
            rand_init_cond_frames_for_train=False, rand_init_cond_frames_for_eval=False,
            forward_backbone_per_frame_for_eval=False,
        ).eval().requires_grad_(False)
        self.student = MultiplexBoxTracker(self.teacher, share_backbone=True,
                                            box_variant=box_variant,
                                            clip_boxes=clip_boxes)
        if box_variant == "detector_rect_v3":
            self.student.decoder.load_detector(checkpoint_path)
        if student_checkpoint_path:
            from .checkpoint import restore_student_weights
            restore_student_weights(self.student, student_checkpoint_path, preserve_backbone=True)
        if compile_teacher_components:
            self._compile_teacher_components()

    def _compile_teacher_components(self):
        """Experimental, opt-in compiler; call only after copying the student."""
        if self.teacher.compile_all_components:
            raise ValueError('Teacher components are already compiled')
        self.teacher.compile_all_components = True
        self.teacher._compile_all_components()
        # Multiplex's official hook uses raw torch.compile. Unlike mask/memory
        # outputs, its encoder result is not cloned before another compiled
        # component runs. Give decoder inputs independently owned storage.
        from sam3.perflib.compile import clone_output_wrapper
        self.teacher.transformer.encoder.forward = clone_output_wrapper(
            self.teacher.transformer.encoder.forward)

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        self.student.train(mode)
        return self

    @torch.no_grad()
    def _teacher_forward(self, batch):
        self.teacher.eval()
        features = self.teacher.backbone.forward_image(NestedTensor(batch.flat_img_batch, None),
                                                       need_sam3_out=False, need_interactive_out=True,
                                                       need_propagation_out=True)
        neck = features['sam2_backbone_out']
        images = neck['backbone_fpn'][-1].tensors
        positions = neck['vision_pos_enc'][-1]
        self.teacher._apply_high_res_feature_projections(features)
        adapted = _SAM2ToSAM3InputAdapter(batch)
        features = self.teacher.prepare_prompt_inputs(features, adapted)
        if self.distill_prompt == 'box':
            # sample_box_points() intentionally adds augmentation noise. Replace
            # it with the exact corners used by MaskToBoxBaseline so teacher and
            # evaluation initialization have identical geometry.
            boxes, valid = masks_to_boxes(features['gt_masks_per_frame'][0][:, 0])
            if not valid.all():
                raise ValueError('Box-prompt distillation requires visible initial objects')
            features['point_inputs_per_frame'][0] = dict(
                point_coords=boxes.reshape(-1, 2, 2) * self.teacher.image_size,
                point_labels=torch.tensor([2, 3], device=boxes.device).expand(len(boxes), -1),
            )
            # The evaluation baseline supplies the initial box once and never
            # enters the correction-click loop. The generic prompt sampler adds
            # frame 0 to this list for point inputs, which would require the
            # dynamic eval-only objects_to_interact metadata.
            features['frames_to_add_correction_pt'] = []
        output = self.teacher.forward_tracking(features, adapted, return_dict=True)
        frames = {**output['cond_frame_outputs'], **output['non_cond_frame_outputs']}
        return images, positions, frames, output['multiplex_state']

    def forward(self, batch):
        results = []
        for v in range(batch.num_videos):
            video = batch if batch.num_videos == 1 else _split_single_video(batch, v)
            images, positions, teacher_frames, mux = self._teacher_forward(video)
            masks = video.masks
            initial_boxes, initial_valid = masks_to_boxes(masks[0])
            if not initial_valid.all():
                raise ValueError('All sampled objects must be visible on the initial frame')
            state = self.student.new_state(len(initial_boxes), images.device, num_frames=len(images))
            # Teacher and student must use exactly the same slot identities for spatial KD.
            state.mux = mux
            outputs = []
            for t in range(len(images)):
                teacher = teacher_frames[t]
                tb, tv = masks_to_boxes(teacher['pred_masks_high_res'][:, 0] > 0)
                tl = teacher['object_score_logits'].detach()
                tv = tv & (tl.squeeze(-1) > 0)
                overrides = {}
                if self.training and self.memory_source == 'teacher' and t > 0:
                    overrides = dict(memory_boxes=tb, memory_presence=tv[:, None].float())
                out = self.student.step_features(images[t:t+1], positions[t:t+1], state,
                                                initial_boxes=initial_boxes if t == 0 else None,
                                                **overrides)
                out.update(teacher_boxes=tb.detach(), teacher_valid=tv.detach(),
                           teacher_logits=tl, teacher_memory=teacher['maskmem_features'].detach(),
                           teacher_ptr=teacher['obj_ptr'].detach(),
                           # Padded pointers are excluded from KD.
                           slot_valid=mux.mux(images.new_ones(len(initial_boxes), 1)).squeeze(-1))
                outputs.append(out)
            results.append((outputs, masks))
        return results


class BoxDistillationLoss(nn.Module):
    def __init__(self, gt_box_weight=5., kd_box_weight=5., giou_weight=2.,
                 presence_weight=1., kd_presence_weight=1., memory_weight=1., pointer_weight=.1,
                 initial_memory_weight=0.):
        super().__init__()
        self.weights = dict(loss_box_gt=gt_box_weight, loss_box_kd=kd_box_weight,
                            loss_giou=giou_weight, loss_presence=presence_weight,
                            loss_presence_kd=kd_presence_weight, loss_memory=memory_weight,
                            loss_pointer=pointer_weight, loss_initial_memory=initial_memory_weight)

    @staticmethod
    def _average(value, valid):
        return (value * valid).sum() / valid.sum().clamp(min=1)

    def forward(self, outputs, targets):
        if len(outputs) != len(targets) or len(outputs) < 2:
            raise ValueError('Distillation needs an aligned clip with at least two frames')
        losses = {k: outputs[0]['boxes'].sum()*0 for k in self.weights}
        # First frame is an input prompt; never include it as a trivial tracking target.
        # Its spatial memory is still a learned recurrent state. Enable this term for
        # a targeted initialization ablation; the default weight is zero for backward
        # compatibility with the original recipe.
        if self.weights['loss_initial_memory']:
            initial = outputs[0]
            if initial['memory'].shape != initial['teacher_memory'].shape:
                raise ValueError('Teacher/student initial memory layout mismatch')
            losses['loss_initial_memory'] = F.mse_loss(
                initial['memory'].float(), initial['teacher_memory'].detach().float())
        for t, out in enumerate(outputs[1:], start=1):
            boxes = out['boxes'].float()
            gt, gv = masks_to_boxes(targets[t])
            tb, tv = out['teacher_boxes'].detach().float(), out['teacher_valid'].detach()
            losses['loss_box_gt'] += self._average((boxes-gt).abs().sum(-1), gv)
            losses['loss_box_kd'] += self._average((boxes-tb).abs().sum(-1), tv)
            losses['loss_giou'] += (self._average(1-aligned_giou(boxes, gt), gv)
                                    + self._average(1-aligned_giou(boxes, tb), tv))
            logits = out['object_score_logits'].float().squeeze(-1)
            losses['loss_presence'] += F.binary_cross_entropy_with_logits(logits, gv.float())
            losses['loss_presence_kd'] += F.binary_cross_entropy_with_logits(
                logits, out['teacher_logits'].detach().float().squeeze(-1).sigmoid())
            if out['memory'].shape != out['teacher_memory'].shape:
                raise ValueError('Teacher/student memory layout mismatch')
            losses['loss_memory'] += F.mse_loss(out['memory'].float(), out['teacher_memory'].detach().float())
            pointer_error = (out['obj_ptr'].float()-out['teacher_ptr'].detach().float()).square().mean(-1)
            losses['loss_pointer'] += self._average(pointer_error, out['slot_valid'])
        losses = {k: v/(len(outputs)-1) for k, v in losses.items()}
        losses['core_loss'] = sum(losses[k]*weight for k, weight in self.weights.items())
        return losses
