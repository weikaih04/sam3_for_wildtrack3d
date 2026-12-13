"""Contracts for the mask-memory model, independent of the retired box student."""
import pytest
import torch
from torch import nn
from training.model.mask_box_joint import MaskBoxMultiplexTrain, MaskBoxMultiTaskLoss
from training.model.sam3_multiplex_train import SAM3MultiplexTrain
from sam3.model.model_misc import MLP


def joint_shell():
    model = MaskBoxMultiplexTrain.__new__(MaskBoxMultiplexTrain)
    nn.Module.__init__(model)
    model.box_head = MLP(16, 16, 4, 3)
    return model


def test_auxiliary_box_output_preserves_mask_memory_and_pointer(monkeypatch):
    model = joint_shell()
    token = torch.randn(3, 16, requires_grad=True)
    out = dict(sam_output_token=token, pred_masks=torch.randn(3, 1, 8, 8),
               maskmem_features=torch.randn(1, 16, 4, 4), obj_ptr=torch.randn(1, 16, 16))
    originals = {k: (v, v.clone()) for k, v in out.items()}
    monkeypatch.setattr(SAM3MultiplexTrain, 'forward_tracking', lambda *a, **kw: [out])
    result = model.forward_tracking()[0]
    assert result['pred_boxes'].shape == (3, 4)
    for k, (ref, value) in originals.items():
        assert result[k] is ref
        torch.testing.assert_close(result[k], value)
    result['pred_boxes'].sum().backward()
    assert token.grad is not None and token.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.box_head.parameters())


class MaskLossStub(nn.Module):
    def forward(self, outputs, targets):
        return {'core_loss': outputs[1]['pred_boxes'].sum() * 0 + 7}


def test_joint_loss_excludes_initial_and_absent_objects():
    loss = MaskBoxMultiTaskLoss(); loss.mask_loss = MaskLossStub()
    masks = torch.zeros(2, 2, 8, 8, dtype=torch.bool)
    masks[:, 0, 2:6, 2:6] = True
    first = torch.rand(2, 4, requires_grad=True)
    later = torch.tensor([[.2, .2, .8, .8], [.1, .1, .9, .9]], requires_grad=True)
    result = loss([{'pred_boxes': first}, {'pred_boxes': later}], masks)
    result['core_loss'].backward()
    assert first.grad is None
    assert later.grad[0].abs().sum() > 0
    assert later.grad[1].abs().sum() == 0
    assert result['core_loss'] > 7


def test_joint_loss_rejects_object_truncation():
    loss = MaskBoxMultiTaskLoss(); loss.mask_loss = MaskLossStub()
    outputs = [{'pred_boxes': torch.rand(1, 4)} for _ in range(2)]
    with pytest.raises(ValueError, match='align exactly'):
        loss(outputs, torch.ones(2, 2, 8, 8, dtype=torch.bool))


def test_repair_config_composes_at_global_scope():
    from hydra import compose, initialize_config_module
    with initialize_config_module(config_module='training.configs', version_base=None):
        cfg = compose(config_name='sam3_multiplex/sam31_sav_mask_box_repair_16gpu',
                      overrides=['scratch.phases_per_epoch=1'])
    assert cfg.trainer.model._target_.endswith('.MaskBoxMultiplexTrain')
    assert cfg.scratch.resolution == 1008
    assert cfg.launcher.num_nodes * cfg.launcher.gpus_per_node == 16
    assert cfg.trainer.loss.all._target_.endswith('.MaskBoxMultiTaskLoss')


def test_joint_checkpoint_is_not_exported_as_release_predictor(monkeypatch):
    from types import SimpleNamespace
    from training.trainer import Trainer
    import training.utils.merge_checkpoint as merge
    def unexpected_merge(*args, **kwargs):
        pytest.fail('Joint auxiliary head cannot be represented in a release predictor')
    monkeypatch.setattr(merge, 'merge_tracker_into_full_ckpt', unexpected_merge)
    trainer = SimpleNamespace(distributed_rank=0, model=joint_shell())
    Trainer._maybe_merge_checkpoint(trainer)


def test_head_learning_rate_only_changes_auxiliary_parameters():
    from hydra import compose, initialize_config_module
    from training.optimizer import construct_optimizer
    from training.utils.train_utils import register_omegaconf_resolvers
    from omegaconf import OmegaConf
    if not OmegaConf.has_resolver('times'):
        register_omegaconf_resolvers()
    with initialize_config_module(config_module='training.configs', version_base=None):
        cfg = compose(config_name='sam3_multiplex/sam31_sav_mask_box_headlr_16gpu')
    model = joint_shell()
    model.mask_decoder = nn.Linear(16, 16)
    model.mask_norm = nn.LayerNorm(16)
    optimizer = construct_optimizer(model, cfg.trainer.optim.optimizer,
                                    cfg.trainer.optim.options)
    head_ids = {id(p) for p in model.box_head.parameters()}
    seen = set()
    for group in optimizer.optimizer.param_groups:
        for parameter in group['params']:
            assert id(parameter) not in seen
            seen.add(id(parameter))
            expected = 1e-4 if id(parameter) in head_ids else 2e-6
            assert group['lr'] == pytest.approx(expected)
    assert seen == {id(p) for p in model.parameters()}
    optimizer.step_schedulers(0.5, 100)
    for group in optimizer.optimizer.param_groups:
        for parameter in group['params']:
            expected = 5.5e-5 if id(parameter) in head_ids else 1.1e-6
            assert group['lr'] == pytest.approx(expected)
