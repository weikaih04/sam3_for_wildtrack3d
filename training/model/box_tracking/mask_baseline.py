"""Streaming official mask tracker baseline with first-frame-only mask/box prompts."""
from types import SimpleNamespace
import torch
from torch.nn import functional as F
from sam3.model.data_misc import NestedTensor
from .geometry import masks_to_boxes


class MaskToBoxBaseline:
    def __init__(self, checkpoint, image_size=672, prompt='box', joint_checkpoint=None, output_kind='mask', return_mask_logits=False):
        from training.model.sam3_multiplex_train import SAM3MultiplexTrain
        if prompt not in ('box', 'mask'):
            raise ValueError('Expected initial box or mask prompt')
        if output_kind not in ('mask', 'box_head'):
            raise ValueError('Unknown output kind')
        if output_kind == 'box_head' and joint_checkpoint is None:
            raise ValueError('Box head requires a joint-model checkpoint')
        self.output_kind = output_kind
        self.return_mask_logits = return_mask_logits
        model_class = SAM3MultiplexTrain
        saved = None
        aligned = False
        model_options = {}
        if joint_checkpoint is not None:
            saved = torch.load(joint_checkpoint, map_location='cpu', weights_only=False)
            state = saved['model']
            if any(k.startswith('student.') for k in state):
                state = {k[len('student.'):]: v for k, v in state.items() if k.startswith('student.')}
            aligned = 'box_norm.weight' in state
            if aligned:
                from training.model.mask_memory_v2 import V2HeadMaskMemoryTrain, reference_policy_from_state
                model_class = V2HeadMaskMemoryTrain
                model_options['reference_policy'] = reference_policy_from_state(state)
            else:
                from training.model.mask_box_joint import MaskBoxMultiplexTrain
                model_class = MaskBoxMultiplexTrain
        self.prompt = prompt
        self.image_size = image_size
        self.teacher = model_class(
            checkpoint_path=str(checkpoint), image_size=image_size,
            freeze_image_encoder=True, num_frames_to_correct_for_eval=1,
            rand_init_cond_frames_for_eval=False,
            **model_options,
        )
        if joint_checkpoint is not None:
            self.teacher.load_state_dict(state, strict=True)
        self.clip_boxes = bool(getattr(self.teacher, 'clip_boxes', False))
        self.reference_policy = getattr(self.teacher, 'reference_policy', 'self' if aligned else None)
        self.box_readout = ('v2_detector_reference_previous_mask' if self.reference_policy == 'previous_mask' else
                            'v2_detector_reference' if aligned else
                            'absolute_xyxy_mlp' if joint_checkpoint else 'mask_to_box')
        self.teacher.cuda().eval().requires_grad_(False)

    def new_state(self, objects, device, num_frames):
        return SimpleNamespace(frame_idx=0, num_frames=num_frames,
            mux=self.teacher.multiplex_controller.get_state(objects, device=device,
                                                           dtype=torch.float32, random=False),
            outputs={'cond_frame_outputs': {}, 'non_cond_frame_outputs': {}})

    @torch.no_grad()
    def step(self, image, state, initial_boxes=None, initial_masks=None):
        first = state.frame_idx == 0
        if first and initial_boxes is None:
            raise ValueError('Initial boxes are required on the first frame')
        if not first and (initial_boxes is not None or initial_masks is not None):
            raise ValueError('No later prompts/corrections are allowed')
        points = masks = None
        if first:
            if self.prompt == 'mask':
                if initial_masks is None:
                    raise ValueError('Mask baseline requires initial masks')
                masks = F.interpolate(initial_masks[:, None].float(),
                                      (self.image_size, self.image_size), mode='nearest')
            else:
                points = dict(point_coords=initial_boxes.reshape(-1, 2, 2)*self.image_size,
                              point_labels=torch.tensor([2, 3], device=image.device).expand(len(initial_boxes), -1))
        current_image, features = self.teacher._prepare_backbone_features_per_frame(
            NestedTensor(image, None), torch.zeros(1, dtype=torch.long, device=image.device),
            need_interactive_out=first, need_propagation_out=True)
        out = self.teacher.track_step(
            frame_idx=state.frame_idx, is_init_cond_frame=first,
            backbone_features_interactive=features.get('interactive'),
            backbone_features_propagation=features['sam2_backbone_out'], image=current_image,
            point_inputs=points, mask_inputs=masks, gt_masks=None,
            frames_to_add_correction_pt=[], output_dict=state.outputs,
            num_frames=state.num_frames, multiplex_state=state.mux)
        state.outputs['cond_frame_outputs' if first else 'non_cond_frame_outputs'][state.frame_idx] = out
        state.frame_idx += 1
        boxes, _ = masks_to_boxes(out['pred_masks_high_res'][:, 0] > 0)
        if self.output_kind == 'box_head':
            # Aligned readout runs in track_step so its reference evolves even
            # when a caller visualizes masks instead of the box head.
            if 'pred_boxes' not in out:
                self.teacher._attach_boxes(out)
            boxes = out['pred_boxes']
        result = dict(boxes=boxes.to(image.device), object_score_logits=out['object_score_logits'])
        if getattr(self, 'return_mask_logits', False):
            result['mask_logits'] = out['pred_masks_high_res']
        return result
