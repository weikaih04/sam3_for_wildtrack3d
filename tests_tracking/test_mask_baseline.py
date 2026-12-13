from types import SimpleNamespace
import pytest
import torch
from training.model.box_tracking.mask_baseline import MaskToBoxBaseline


class Teacher:
    def _prepare_backbone_features_per_frame(self, image, ids, **kwargs):
        self.features = kwargs
        return image.tensors, {'interactive': {}, 'sam2_backbone_out': {}}

    def track_step(self, **kwargs):
        self.inputs = kwargs
        mask = torch.full((1, 1, 8, 8), -1.)
        mask[:, :, 2:6, 1:5] = 1.
        return {'pred_masks_high_res': mask, 'object_score_logits': torch.ones(1, 1)}


def setup(prompt):
    model = MaskToBoxBaseline.__new__(MaskToBoxBaseline)
    model.output_kind = 'mask'
    model.prompt, model.image_size, model.teacher = prompt, 8, Teacher()
    state = SimpleNamespace(frame_idx=0, num_frames=12, mux=object(),
        outputs={'cond_frame_outputs': {}, 'non_cond_frame_outputs': {}})
    return model, state


def test_box_prompt_uses_same_normalized_box_and_never_future_gt():
    model, state = setup('box')
    image = torch.zeros(1, 3, 8, 8)
    box = torch.tensor([[.125, .25, .625, .75]])
    result = model.step(image, state, initial_boxes=box)
    args = model.teacher.inputs
    torch.testing.assert_close(args['point_inputs']['point_coords'], box.reshape(1, 2, 2)*8)
    assert args['point_inputs']['point_labels'].tolist() == [[2, 3]]
    assert args['gt_masks'] is None and args['frames_to_add_correction_pt'] == []
    torch.testing.assert_close(result['boxes'], box)
    model.step(image, state)
    args = model.teacher.inputs
    assert args['point_inputs'] is None and args['mask_inputs'] is None and args['gt_masks'] is None
    assert args['num_frames'] == 12 and not args['is_init_cond_frame']
    assert set(state.outputs['cond_frame_outputs']) == {0}
    assert set(state.outputs['non_cond_frame_outputs']) == {1}


def test_mask_prompt_only_initial_conditioning_and_missing_mask_rejected():
    model, state = setup('mask')
    image = torch.zeros(1, 3, 8, 8); box = torch.tensor([[0., 0., 1., 1.]])
    with pytest.raises(ValueError, match='requires initial masks'):
        model.step(image, state, initial_boxes=box)
    model.step(image, state, initial_boxes=box, initial_masks=torch.ones(1, 4, 4))
    assert model.teacher.inputs['mask_inputs'].shape == (1, 1, 8, 8)
    assert model.teacher.inputs['point_inputs'] is None
    with pytest.raises(ValueError, match='No later prompts'):
        model.step(image, state, initial_boxes=box)
