"""Projection gradients, native output preservation, and selective tuning."""
import pytest
import torch
from torch import nn
from training.model.mask_projection import MaskProjectionTrain, MaskProjectionLoss, box_projection_loss
from training.model.box_tracking.geometry import masks_to_boxes


def test_projection_moves_foreground_and_background_in_correct_directions():
    target = torch.zeros(1, 5, 9, dtype=torch.bool)
    target[:, 1:4, 2:7] = True
    logits = torch.zeros(1, 1, 5, 9, requires_grad=True)
    box_projection_loss(logits, target).backward()
    assert logits.grad[0, 0, 2, 4] < 0  # gradient descent raises foreground logits
    assert logits.grad[0, 0, 0, 0] > 0  # lowers predictions outside both intervals
    assert torch.isfinite(logits.grad).all()


def test_projection_targets_box_interval_even_for_disconnected_masks():
    sparse = torch.zeros(1, 7, 11, dtype=torch.bool)
    sparse[:, 1, 2] = True
    sparse[:, 5, 8] = True
    dense = torch.zeros_like(sparse)
    dense[:, 1:6, 2:9] = True
    logits = torch.randn(1, 1, 7, 11)
    torch.testing.assert_close(box_projection_loss(logits, sparse), box_projection_loss(logits, dense))


def test_projection_ignores_absent_and_supports_resolution_change():
    logits = torch.zeros(2, 1, 3, 4, requires_grad=True)
    target = torch.zeros(2, 6, 8, dtype=torch.bool)
    target[0, 1:4, 2:6] = True
    box_projection_loss(logits, target).backward()
    assert logits.grad[0].abs().sum() > 0
    assert logits.grad[1].abs().sum() == 0
    empty = torch.randn(2, 1, 3, 4, requires_grad=True)
    box_projection_loss(empty, torch.zeros_like(target)).backward()
    assert empty.grad.abs().sum() == 0


def test_hard_boxes_preserve_native_outputs_without_using_auxiliary_head():
    model = MaskProjectionTrain.__new__(MaskProjectionTrain)
    nn.Module.__init__(model)
    logits = torch.full((2, 1, 5, 9), -10.)
    logits[0, :, 1:4, 2:7] = 10.
    out = {'pred_masks_high_res': logits, 'maskmem_features': torch.randn(1, 4, 5, 9),
           'obj_ptr': torch.randn(1, 4)}
    refs = dict(out)
    result = model._attach_boxes(out)
    expected, _ = masks_to_boxes(logits[:, 0] > 0)
    torch.testing.assert_close(result['pred_boxes'], expected)
    for name in refs:
        assert result[name] is refs[name]


def test_only_native_mask_output_layers_are_trainable():
    model = MaskProjectionTrain.__new__(MaskProjectionTrain)
    nn.Module.__init__(model)
    model.sam_mask_decoder = nn.ModuleDict({
        'output_hypernetworks_mlps': nn.Linear(3, 3), 'output_upscaling': nn.Linear(3, 3),
        'transformer': nn.Linear(3, 3), 'pred_obj_score_head': nn.Linear(3, 1)})
    model.box_head = nn.Linear(3, 4)
    model.maskmem_backbone = nn.Linear(3, 3)
    selected = model.configure_projection_parameters()
    assert len(selected) == 4
    assert all(p.requires_grad == ('output_' in name) for name,p in model.named_parameters())


class NativeStub(nn.Module):
    def forward(self, outputs, targets):
        return {'core_loss': outputs[0]['pred_masks_high_res'].sum() * 0 + 7}


def test_projection_excludes_prompt_frame_and_adds_to_native_loss():
    loss = MaskProjectionLoss(projection_weight=2.)
    loss.mask_loss = NativeStub()
    masks = torch.ones(2, 1, 5, 9, dtype=torch.bool)
    first = torch.zeros(1, 1, 5, 9, requires_grad=True)
    later = torch.zeros_like(first, requires_grad=True)
    result = loss([{'pred_masks_high_res': first}, {'pred_masks_high_res': later}], masks)
    torch.testing.assert_close(result['core_loss'], 7 + 2 * result['loss_box_projection'])
    result['core_loss'].backward()
    assert first.grad.abs().sum() == 0
    assert later.grad.abs().sum() > 0


def test_config_composes_and_instantiates_native_loss(monkeypatch):
    from hydra import compose, initialize_config_module
    from hydra.utils import instantiate
    monkeypatch.setenv('SAM31_JOINT_INIT', '/example/checkpoint.pt')
    with initialize_config_module(config_module='training.configs', version_base=None):
        cfg = compose(config_name='sam3_multiplex/sam31_sav_mask_projection_16gpu')
    loss = instantiate(cfg.trainer.loss.all)
    assert isinstance(loss, MaskProjectionLoss)
    assert cfg.trainer.model.joint_init_checkpoint == '/example/checkpoint.pt'
    assert cfg.scratch.resolution == 1008
    assert cfg.scratch.base_lr == 2e-7
    assert cfg.trainer.checkpoint.save_freq == 1


def test_rejects_direct_box_head_loss():
    with pytest.raises(ValueError, match='disabled'):
        MaskProjectionLoss(box_weight=1.)
