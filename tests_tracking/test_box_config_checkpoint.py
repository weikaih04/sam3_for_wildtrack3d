"""CPU contracts for preset wiring and teacher-free training/student checkpoints."""
import inspect
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from omegaconf import OmegaConf

from training.model.box_tracking.checkpoint import export_student, restore_student_weights
from training.model.box_tracking.distillation import MultiplexBoxDistillation
from training.model.sam3_multiplex_train import SAM3MultiplexTrain
from training.optimizer import construct_optimizer
from training.utils.checkpoint_utils import (
    assert_skipped_parameters_are_frozen,
    exclude_params_matching_unix_pattern,
    load_state_dict_into_model,
)
from training.utils import train_utils

CONFIGS = Path(__file__).resolve().parents[1] / 'training/configs/sam3_multiplex'


def preset(stage):
    for key, resolver in [('times', lambda a, b: a*b), ('divide', lambda a, b: a/b)]:
        if not OmegaConf.has_resolver(key):
            OmegaConf.register_new_resolver(key, resolver)
    return OmegaConf.load(CONFIGS / f'sam31_sav_{stage}.yaml')


class TinyStudent(nn.Module):
    image_size = 672
    multiplex_count = 16
    num_maskmem = 7
    use_rope_real = False

    def __init__(self, backbone=None):
        super().__init__()
        self.backbone = backbone if backbone is not None else nn.Linear(2, 2)
        self.backbone.requires_grad_(False)
        self.head = nn.Sequential(nn.Linear(2, 2), nn.LayerNorm(2))


def tiny_pair():
    pair = nn.Module()
    pair.teacher = nn.Module()
    pair.teacher.backbone = nn.Linear(2, 2)
    pair.teacher.mask_head = nn.Linear(2, 2)
    pair.teacher.requires_grad_(False)
    pair.student = TinyStudent(pair.teacher.backbone)
    return pair


@pytest.mark.parametrize('stage,cls', [('mp4', SAM3MultiplexTrain),
                                      ('box_warmup', MultiplexBoxDistillation),
                                      ('box_distill', MultiplexBoxDistillation)])
def test_presets_bind_real_model_constructor_and_schedule(stage, cls, monkeypatch):
    monkeypatch.delenv('BOX_STUDENT_CHECKPOINT', raising=False)
    cfg = preset(stage)
    model = OmegaConf.to_container(cfg.trainer.model, resolve=True)
    model.pop('_target_')
    inspect.signature(cls).bind(**model)
    assert cfg.trainer.max_epochs == cfg.scratch.num_epochs * cfg.scratch.phases_per_epoch
    assert cfg.trainer.optim.options.lr[0].scheduler.start_value == cfg.scratch.base_lr
    assert cfg.trainer.optim.options.lr[0].scheduler.end_value == cfg.scratch.base_lr / 10
    assert cfg.trainer.data.train.datasets[0].dataset.datasets[0].sampler.num_frames >= 2
    if stage.startswith('box_'):
        assert cfg.trainer.model.memory_source == ('teacher' if stage == 'box_warmup' else 'predicted')
        assert cfg.trainer.checkpoint.skip_saving_parameters == ['teacher.*']
        assert cfg.trainer.checkpoint.initialize_after_preemption
        assert cfg.launcher.experiment_log_dir == cfg.paths.log_dir
        assert cfg.trainer.checkpoint.save_dir == cfg.paths.log_dir + '/checkpoints'


def test_stage2_export_load_is_strict_and_has_no_teacher(tmp_path):
    source, target = TinyStudent(), TinyStudent()
    path = tmp_path / 'student.pt'
    export_student(source, path, trained=True)
    payload = torch.load(path, weights_only=True)
    assert payload['trained'] is True
    assert payload['format'] == 'sam31_multiplex_box_v2'
    assert not any(k.startswith('teacher.') for k in payload['model'])
    restore_student_weights(target, path)
    for name, value in source.state_dict().items():
        torch.testing.assert_close(target.state_dict()[name], value)
    del payload['model']['head.0.weight']
    torch.save(payload, path)
    with pytest.raises(RuntimeError, match='Missing key'):
        restore_student_weights(target, path)


def test_clip_box_mode_is_explicit_in_checkpoint_architecture(tmp_path):
    source, target = TinyStudent(), TinyStudent()
    source.clip_boxes = True
    target.clip_boxes = True
    path = tmp_path / 'clipped.pt'
    export_student(source, path, trained=True)
    payload = torch.load(path, weights_only=True)
    assert payload['architecture']['clip_boxes'] is True
    restore_student_weights(target, path)
    for name, value in source.state_dict().items():
        torch.testing.assert_close(target.state_dict()[name], value)


@pytest.mark.parametrize('field,value', [('image_size', 1008), ('multiplex_count', 8),
                                        ('num_maskmem', 3), ('use_rope_real', True)])
def test_export_rejects_architecture_mismatch_before_loading(tmp_path, field, value):
    student = TinyStudent()
    path = tmp_path / 'student.pt'
    export_student(student, path)
    setattr(student, field, value)
    with pytest.raises(ValueError, match='architecture mismatch'):
        restore_student_weights(student, path)


def test_export_rejects_mask_or_teacher_weights(tmp_path):
    student = TinyStudent()
    student.mask_downsampler = nn.Linear(2, 2)
    with pytest.raises(ValueError, match='Mask/teacher'):
        export_student(student, tmp_path / 'invalid.pt')
    assert not (tmp_path / 'invalid.pt').exists()


def test_skip_teacher_preserves_shared_backbone_and_resumes_student(tmp_path):
    source, restored = tiny_pair(), tiny_pair()
    assert_skipped_parameters_are_frozen(source, ['teacher.*'])
    saved = exclude_params_matching_unix_pattern(['teacher.*'], source.state_dict())
    assert 'student.backbone.weight' in saved
    assert not any(k.startswith('teacher.') for k in saved)
    teacher_head = restored.teacher.mask_head.weight.detach().clone()
    load_state_dict_into_model(saved, restored, ignore_missing_keys=['teacher.*'])
    assert restored.teacher.backbone is restored.student.backbone
    torch.testing.assert_close(restored.teacher.backbone.weight, source.teacher.backbone.weight)
    torch.testing.assert_close(restored.teacher.mask_head.weight, teacher_head)
    for name, value in source.student.state_dict().items():
        torch.testing.assert_close(restored.student.state_dict()[name], value)
    saved.pop('student.head.0.weight')
    with pytest.raises(KeyError):
        load_state_dict_into_model(saved, restored, ignore_missing_keys=['teacher.*'])


def test_config_optimizer_alias_dedup_and_frozen_teacher_stability():
    pair = tiny_pair()
    cfg = preset('box_distill')
    optim = construct_optimizer(pair, cfg.trainer.optim.optimizer, cfg.trainer.optim.options)
    grouped = [p for group in optim.optimizer.param_groups for p in group['params']]
    assert len(grouped) == len({id(p) for p in grouped})
    assert {id(p) for p in grouped} == {id(p) for p in pair.parameters()}
    before = {k: v.detach().clone() for k, v in pair.teacher.state_dict().items()}
    loss = pair.student.head(pair.student.backbone(torch.tensor([[1., 2.]]))).square().sum()
    loss.backward()
    optim.step(0., 0)
    for name, value in pair.teacher.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    assert all(p.grad is None and p not in optim.optimizer.state for p in pair.teacher.parameters())
    assert all(p in optim.optimizer.state for p in pair.student.head.parameters())


def test_environment_logging_does_not_write_credentials(monkeypatch, caplog):
    # Replace the environment entirely, so the test never reads or records real secrets.
    monkeypatch.setattr(train_utils.os, 'environ', {'HF_TOKEN': 'fake-secret-test-value',
                                                  'AWS_SECRET_ACCESS_KEY': 'fake-cloud-secret',
                                                  'WORLD_SIZE': '1'})
    with caplog.at_level(logging.INFO):
        train_utils.log_env_variables()
    assert 'fake-secret-test-value' not in caplog.text
    assert 'fake-cloud-secret' not in caplog.text


def test_stage2_rejects_different_foundation_without_mutating_shared_teacher(tmp_path):
    pair = tiny_pair()
    exported = TinyStudent()
    exported.load_state_dict(pair.student.state_dict())
    path = tmp_path / 'stage1.pt'
    with torch.no_grad():
        exported.head[0].weight.add_(1.)
    export_student(exported, path, trained=True)
    restore_student_weights(pair.student, path, preserve_backbone=True)
    torch.testing.assert_close(pair.student.head[0].weight, exported.head[0].weight)
    before = {k: v.clone() for k, v in pair.state_dict().items()}
    with torch.no_grad():
        exported.backbone.weight.add_(1.)
        exported.head[0].weight.add_(1.)
    export_student(exported, path, trained=True)
    with pytest.raises(ValueError):
        restore_student_weights(pair.student, path, preserve_backbone=True)
    for name, value in pair.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    # Standalone restore can intentionally replace the backbone.
    restore_student_weights(pair.student, path)
    torch.testing.assert_close(pair.student.backbone.weight, exported.backbone.weight)


def test_export_cli_forwards_nondefault_architecture(monkeypatch, tmp_path):
    import sys
    from training.scripts import export_box_student as cli
    received = {}

    def fake_distiller(**kwargs):
        received.update(kwargs)
        return SimpleNamespace(student=TinyStudent())

    exported = []
    monkeypatch.setattr(cli, 'MultiplexBoxDistillation', fake_distiller)
    monkeypatch.setattr(cli, 'export_student', lambda *args, **kwargs: exported.append((args, kwargs)))
    monkeypatch.setattr(sys, 'argv', ['export_box_student', '--mask-checkpoint', 'fake-mask.pt',
                                    '--output', str(tmp_path / 'student.pt'), '--image-size', '1008',
                                    '--multiplex-count', '8', '--num-maskmem', '3', '--use-rope-real'])
    cli.main()
    assert received['image_size'] == 1008
    assert received['multiplex_count'] == 8
    assert received['num_maskmem'] == 3
    assert received['use_rope_real'] is True
    assert len(exported) == 1 and exported[0][1]['trained'] is False


def test_standalone_loader_requires_only_exported_student(monkeypatch, tmp_path):
    from training.model.box_tracking import checkpoint as checkpoint_module
    from training.model.box_tracking import tracker as tracker_module
    from training.model import sam3_multiplex_train as teacher_module
    source = TinyStudent()
    path = tmp_path / 'standalone.pt'
    export_student(source, path, trained=True)
    builds = []

    def architecture_only_template(**kwargs):
        builds.append(kwargs)
        assert not kwargs.get('checkpoint_path')
        return object()

    def tiny_tracker(template, share_backbone):
        assert share_backbone is True
        return TinyStudent()

    monkeypatch.setattr(teacher_module, 'SAM3MultiplexTrain', architecture_only_template)
    monkeypatch.setattr(tracker_module, 'MultiplexBoxTracker', tiny_tracker)
    restored = checkpoint_module.load_student(path, device='cpu')
    assert builds and restored.training is False
    for name, value in source.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value)


def test_legacy_averaged_token_export_rejected_before_load_or_construction(monkeypatch, tmp_path):
    from training.model.box_tracking import checkpoint as checkpoint_module
    from training.model import sam3_multiplex_train as teacher_module
    student = TinyStudent()
    path = tmp_path / 'legacy-v1.pt'
    export_student(student, path)
    legacy = torch.load(path, weights_only=True)
    legacy['format'] = 'sam31_multiplex_box_v1'
    torch.save(legacy, path)
    before = {name: tensor.clone() for name, tensor in student.state_dict().items()}

    def no_legacy_template(**kwargs):
        pytest.fail('An incompatible legacy export must be rejected before constructing a model')

    monkeypatch.setattr(teacher_module, 'SAM3MultiplexTrain', no_legacy_template)
    with pytest.raises(ValueError):
        restore_student_weights(student, path)
    with pytest.raises(ValueError):
        checkpoint_module.load_student(path)
    for name, tensor in student.state_dict().items():
        torch.testing.assert_close(tensor, before[name], rtol=0, atol=0)


def test_real_quality_head_stays_frozen_and_survives_stage2_restore(tmp_path):
    # Use actual tracker initialization to catch its blanket unfreeze overriding the
    # decoder's frozen selection head; small feature grid and no ViT allocation.
    from tests_tracking.test_box_tracking import make_student
    from training.model.box_tracking.tracker import MultiplexBoxTracker
    student, teacher = make_student()
    selected_quality = student.decoder.quality_head
    assert all(not parameter.requires_grad for parameter in selected_quality.parameters())
    for name, value in teacher.sam_mask_decoder.iou_prediction_head.state_dict().items():
        torch.testing.assert_close(selected_quality.state_dict()[name], value)
    assert selected_quality is not teacher.sam_mask_decoder.iou_prediction_head
    assert all(a.data_ptr() != b.data_ptr() for a, b in zip(
        selected_quality.parameters(), teacher.sam_mask_decoder.iou_prediction_head.parameters()))
    student.train()
    assert all(not parameter.requires_grad for parameter in selected_quality.parameters())
    assert any(parameter.requires_grad for parameter in student.decoder.box_head.parameters())
    assert 'object_score_logit_threshold' in dict(student.named_buffers())
    student.object_score_logit_threshold.fill_(0.25)
    path = tmp_path / 'stage1-v2.pt'
    export_student(student, path, trained=True)
    restored = MultiplexBoxTracker(teacher, share_backbone=True)
    with torch.no_grad():
        for parameter in restored.decoder.quality_head.parameters():
            parameter.zero_()
    restore_student_weights(restored, path, preserve_backbone=True)
    assert restored.backbone is teacher.backbone
    torch.testing.assert_close(restored.object_score_logit_threshold,
                               student.object_score_logit_threshold)
    assert all(not parameter.requires_grad for parameter in restored.decoder.quality_head.parameters())
    for name, tensor in selected_quality.state_dict().items():
        torch.testing.assert_close(restored.decoder.quality_head.state_dict()[name], tensor)


def test_preserve_backbone_regenerates_only_rope_buffers(tmp_path):
    from copy import deepcopy
    source = TinyStudent()
    source.backbone.register_buffer('freqs_cis', torch.ones(4, 2))
    target = deepcopy(source)
    target.backbone.freqs_cis = torch.full((9, 2), 3.)
    path = tmp_path / 'student.pt'
    export_student(source, path)
    restore_student_weights(target, path, preserve_backbone=True)
    torch.testing.assert_close(target.backbone.freqs_cis, torch.full((9, 2), 3.))
    torch.testing.assert_close(target.backbone.weight, source.backbone.weight)
    state = torch.load(path, weights_only=True)
    state['model']['backbone.weight'] += 1
    torch.save(state, path)
    with pytest.raises(ValueError, match='backbone differs'):
        restore_student_weights(target, path, preserve_backbone=True)


def test_preserve_backbone_does_not_hide_missing_tracker_weights(tmp_path):
    student = TinyStudent()
    path = tmp_path / 'student.pt'
    export_student(student, path)
    state = torch.load(path, weights_only=True)
    del state['model']['head.0.weight']
    torch.save(state, path)
    with pytest.raises(ValueError, match='checkpoint mismatch'):
        restore_student_weights(student, path, preserve_backbone=True)
