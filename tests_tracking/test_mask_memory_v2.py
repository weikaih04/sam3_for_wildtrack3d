"""Regression checks against the validated V2 implementation, not a new formula."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sam3.model.box_ops import box_xyxy_to_cxcywh
from sam3.model.model_misc import MLP
from training.model.sam3_multiplex_train import SAM3MultiplexTrain
from training.model.box_tracking.aligned_modules import DetectorReferenceBoxDecoder
from training.model.box_tracking.distillation import BoxDistillationLoss
from training.model.mask_memory_v2 import (
    V2HeadMaskMemoryTrain, NativeMaskV2Loss, load_v2_readout,
    load_native_mask_weights, exact_box_prompts, _copy_feature_containers,
    REFERENCE_POLICY_KEY, load_joint_tracking_weights, reference_policy_from_state,
)


def shell():
    model = V2HeadMaskMemoryTrain.__new__(V2HeadMaskMemoryTrain)
    nn.Module.__init__(model)
    model.image_size = 1008
    model.multiplex_count = 16
    model.clip_boxes = True
    model.object_score_logit_threshold = 0.
    model.box_head = MLP(16, 16, 4, 3)
    model.box_norm = nn.LayerNorm(16)
    return model


def v2_checkpoint(model):
    return dict(format='sam31_multiplex_box_v3', trained=True,
                architecture=dict(box_variant='detector_rect_v3', image_size=1008,
                                  multiplex_count=16, clip_boxes=True),
                model={**{'decoder.box_head.' + k: v for k, v in model.box_head.state_dict().items()},
                       **{'decoder.box_norm.' + k: v for k, v in model.box_norm.state_dict().items()}})


def test_readout_matches_v2_outputs_and_gradients():
    model = shell()
    v2 = SimpleNamespace(box_head=deepcopy(model.box_head), box_norm=deepcopy(model.box_norm))
    token = torch.randn(5, 16, requires_grad=True)
    other = token.detach().clone().requires_grad_()
    ref = torch.rand(5, 4) * .5 + .2
    out = dict(sam_output_token=token, object_score_logits=torch.ones(5, 1))
    actual = model.attach_reference_boxes(out, ref)['pred_boxes']
    expected = DetectorReferenceBoxDecoder._predict_boxes(v2, other, ref).clamp(0., 1.)
    torch.testing.assert_close(actual, expected, rtol=0., atol=0.)
    actual.square().sum().backward(); expected.square().sum().backward()
    torch.testing.assert_close(token.grad, other.grad, rtol=0., atol=0.)
    for left, right in zip(model.box_head.parameters(), v2.box_head.parameters()):
        torch.testing.assert_close(left.grad, right.grad, rtol=0., atol=0.)


def test_v2_head_and_norm_transfer_is_exact(tmp_path):
    source, target = shell(), shell()
    target.mask_branch = nn.Linear(16, 16)
    before = deepcopy(target.mask_branch.state_dict())
    path = tmp_path / 'v2.pt'; torch.save(v2_checkpoint(source), path)
    load_v2_readout(target, path)
    for name in ('box_head', 'box_norm'):
        for key, value in getattr(source, name).state_dict().items():
            torch.testing.assert_close(value, getattr(target, name).state_dict()[key], rtol=0., atol=0.)
    for key, value in before.items():
        torch.testing.assert_close(value, target.mask_branch.state_dict()[key], rtol=0., atol=0.)


@pytest.mark.parametrize('change', ['untrained', 'resolution', 'clipping', 'missing_norm'])
def test_transfer_rejects_incompatible_checkpoint(tmp_path, change):
    model = shell(); saved = v2_checkpoint(model)
    if change == 'untrained': saved['trained'] = False
    if change == 'resolution': saved['architecture']['image_size'] = 672
    if change == 'clipping': saved['architecture']['clip_boxes'] = False
    if change == 'missing_norm': del saved['model']['decoder.box_norm.weight']
    path = tmp_path / 'wrong.pt'; torch.save(saved, path)
    with pytest.raises((ValueError, RuntimeError)):
        load_v2_readout(model, path)


def test_native_initialization_preserves_v2_head(tmp_path):
    model = shell(); model.mask_branch = nn.Linear(16, 16)
    old = {k: v.clone() for k, v in model.box_head.state_dict().items()}
    native = {'mask_branch.weight': torch.zeros_like(model.mask_branch.weight),
              'mask_branch.bias': torch.zeros_like(model.mask_branch.bias),
              'box_head.retired_random_mlp': torch.ones(1)}
    path = tmp_path / 'native.pt'; torch.save({'model': native}, path)
    load_native_mask_weights(model, path)
    assert not model.mask_branch.weight.any()
    for key, value in old.items(): torch.testing.assert_close(value, model.box_head.state_dict()[key])
    del native['mask_branch.bias']; torch.save({'model': native}, path)
    with pytest.raises(ValueError, match='every native'):
        load_native_mask_weights(model, path)


@pytest.mark.parametrize('wrapped', [False, True])
@pytest.mark.parametrize('policy', ['self', 'previous_mask'])
def test_streaming_loader_strictly_restores_native_v2_checkpoint(tmp_path, monkeypatch, wrapped, policy):
    from training.model.box_tracking.mask_baseline import MaskToBoxBaseline
    original = shell(); original.mask_branch = nn.Linear(16, 16)
    original.reference_policy = policy
    if policy == 'previous_mask':
        original.register_buffer(REFERENCE_POLICY_KEY, torch.tensor(1))
    state = original.state_dict()
    if wrapped:
        state = {'student.' + k: v for k, v in state.items()}
        state['teacher.unrelated'] = torch.ones(1)
    path = tmp_path / 'joint.pt'; torch.save({'model': state}, path)
    def tiny_native(self, *args, **kwargs):
        nn.Module.__init__(self)
        self.image_size = 1008; self.hidden_dim = 16; self.multiplex_count = 16
        self.mask_branch = nn.Linear(16, 16)
    monkeypatch.setattr(SAM3MultiplexTrain, '__init__', tiny_native)
    monkeypatch.setattr(V2HeadMaskMemoryTrain, 'cuda', lambda self: self)
    runner = MaskToBoxBaseline('unused', image_size=1008, joint_checkpoint=path, output_kind='box_head')
    assert isinstance(runner.teacher, V2HeadMaskMemoryTrain)
    assert runner.clip_boxes and runner.reference_policy == policy
    assert runner.box_readout == ('v2_detector_reference_previous_mask' if policy == 'previous_mask' else 'v2_detector_reference')
    for key, value in original.state_dict().items():
        torch.testing.assert_close(value, runner.teacher.state_dict()[key], rtol=0., atol=0.)


def test_reference_detaches_and_holds_absent_object():
    model = shell()
    ref = torch.tensor([[.2, .3, .2, .2], [.7, .6, .3, .2]], requires_grad=True)
    out = dict(sam_output_token=torch.randn(2, 16), object_score_logits=torch.tensor([[1.], [-1.]]))
    model.attach_reference_boxes(out, ref)
    torch.testing.assert_close(out['next_box_reference'][1], ref[1])
    torch.testing.assert_close(out['next_box_reference'][0], box_xyxy_to_cxcywh(out['pred_boxes'])[0])
    assert not out['next_box_reference'].requires_grad
    model.attach_reference_boxes(out, ref, initial=True)
    torch.testing.assert_close(out['next_box_reference'], ref)


def mask_anchor_shell():
    model = shell()
    model.reference_policy = 'previous_mask'
    model.register_buffer(REFERENCE_POLICY_KEY, torch.tensor(1))
    return model


def test_mask_reference_is_per_object_detached_and_holds_absence_or_empty_mask():
    model = mask_anchor_shell()
    ref = torch.tensor([[.5,.5,.4,.4]]*3, requires_grad=True)
    mask = torch.full((3,1,8,8), -10., requires_grad=True)
    with torch.no_grad():
        mask[:2,:,1:4,2:6] = 10.
    out = dict(sam_output_token=torch.randn(3,16), object_score_logits=torch.tensor([[1.],[-1.],[1.]]),
               pred_masks_high_res=mask)
    model.attach_reference_boxes(out,ref)
    expected = box_xyxy_to_cxcywh(torch.tensor([[2/8,1/8,6/8,4/8]]))
    torch.testing.assert_close(out['next_box_reference'][:1],expected,rtol=0,atol=0)
    # Shared V2 helper round-trips cxcywh -> xyxy -> cxcywh in FP32.
    torch.testing.assert_close(out['next_box_reference'][1:],ref[1:],rtol=0,atol=1e-7)
    assert not out['next_box_reference'].requires_grad
    out['pred_boxes'].sum().backward()
    assert mask.grad is None


def test_current_mask_and_box_perturbations_do_not_rewrite_native_memory():
    model = mask_anchor_shell()
    ref = torch.tensor([[.5,.5,.4,.4]])
    original = dict(sam_output_token=torch.randn(1,16),object_score_logits=torch.ones(1,1),
                    pred_masks_high_res=torch.full((1,1,8,8),-10.),
                    maskmem_features=torch.randn(1,16,4,4),obj_ptr=torch.randn(1,16,16))
    original['pred_masks_high_res'][:,:,1:4,2:6]=10
    out = model.attach_reference_boxes(dict(original),ref)
    changed_mask = dict(original,pred_masks_high_res=original['pred_masks_high_res'].clone())
    changed_mask['pred_masks_high_res'][:]=-10
    changed_mask['pred_masks_high_res'][:,:,4:8,0:2]=10
    altered = model.attach_reference_boxes(changed_mask,ref)
    # Current segmentation is only written as a NEXT-frame anchor. The head
    # reads the existing token and previous anchor, never current mask boxes.
    torch.testing.assert_close(out['pred_boxes'],altered['pred_boxes'],rtol=0,atol=0)
    assert not torch.equal(out['next_box_reference'],altered['next_box_reference'])
    for parameter in model.box_head.parameters():
        with torch.no_grad(): parameter.add_(.2)
    new_head = model.attach_reference_boxes(dict(original),ref)
    torch.testing.assert_close(new_head['next_box_reference'],out['next_box_reference'],rtol=0,atol=0)
    for key in ('sam_output_token','maskmem_features','obj_ptr','pred_masks_high_res','object_score_logits'):
        assert new_head[key] is original[key]
    model.attach_reference_boxes(dict(original),ref,initial=True)
    torch.testing.assert_close(model.attach_reference_boxes(dict(original),ref,initial=True)['next_box_reference'],ref)


def test_joint_initialization_preserves_all_weights_without_reusing_optimizer(tmp_path):
    source = shell(); source.mask_branch=nn.Linear(16,16)
    target = mask_anchor_shell(); target.mask_branch=nn.Linear(16,16)
    state = {'student.'+k:v for k,v in source.state_dict().items()}
    state['teacher.unrelated']=torch.ones(1)
    path=tmp_path/'joint.pt'; torch.save({'model':state,'optimizer':{'ignored':123}},path)
    load_joint_tracking_weights(target,path)
    for key,value in source.state_dict().items():
        torch.testing.assert_close(target.state_dict()[key],value,rtol=0,atol=0)
    assert reference_policy_from_state(target.state_dict())=='previous_mask'
    del state['student.box_norm.weight']; torch.save({'model':state},path)
    with pytest.raises(ValueError,match='all native, V2 head'):
        load_joint_tracking_weights(target,path)


def test_policy_marker_prevents_silent_checkpoint_or_resume_changes():
    old,new = shell(),mask_anchor_shell()
    assert reference_policy_from_state(old.state_dict())=='self'
    with pytest.raises(RuntimeError): new.load_state_dict(old.state_dict(),strict=True)
    with pytest.raises(RuntimeError): old.load_state_dict(new.state_dict(),strict=True)
    invalid = dict(new.state_dict()); invalid[REFERENCE_POLICY_KEY]=torch.tensor(2)
    with pytest.raises(ValueError): reference_policy_from_state(invalid)
    with pytest.raises(RuntimeError,match='reference policy'):
        new.load_state_dict(invalid,strict=True)


def test_readout_cannot_modify_masks_memory_or_pointer():
    model = shell()
    out = dict(sam_output_token=torch.randn(2, 16), object_score_logits=torch.ones(2, 1),
               pred_masks_high_res=torch.randn(2, 1, 16, 16),
               maskmem_features=torch.randn(1, 16, 4, 4), obj_ptr=torch.randn(1, 16, 16))
    original = {k: (v, v.clone()) for k, v in out.items()}
    model.attach_reference_boxes(out, torch.rand(2, 4) * .5 + .2)
    for key, (obj, value) in original.items():
        assert out[key] is obj
        torch.testing.assert_close(out[key], value, rtol=0., atol=0.)


def test_streaming_reference_is_per_video_and_uses_initial_prompt(monkeypatch):
    model = shell()
    def native(self, **kwargs):
        return dict(sam_output_token=torch.randn(2, 16), object_score_logits=torch.ones(2, 1))
    monkeypatch.setattr(SAM3MultiplexTrain, 'track_step', native)
    for prompt in (torch.tensor([[.1, .2, .4, .6], [.6, .2, .8, .5]]),
                   torch.tensor([[.3, .1, .7, .8], [.2, .4, .4, .9]])):
        history = dict(cond_frame_outputs={}, non_cond_frame_outputs={})
        points = dict(point_coords=prompt.reshape(2, 2, 2) * 1008,
                      point_labels=torch.tensor([2, 3]).expand(2, -1))
        first = model.track_step(frame_idx=0, point_inputs=points, output_dict=history)
        history['cond_frame_outputs'][0] = first
        later = model.track_step(frame_idx=1, point_inputs=None, output_dict=history)
        torch.testing.assert_close(later['box_reference'], box_xyxy_to_cxcywh(prompt))
        assert not later['box_reference'].requires_grad
    with pytest.raises(ValueError, match='later annotation'):
        model.track_step(frame_idx=1, point_inputs=points, output_dict=history)
    with pytest.raises(ValueError, match='Missing previous'):
        model.track_step(frame_idx=2, point_inputs=None, output_dict=history)


class MaskStub(nn.Module):
    def forward(self, outputs, targets):
        return dict(core_loss=outputs[-1]['boxes'].sum() * 0 + 7.)


def loss_inputs():
    masks = torch.zeros(3, 2, 8, 8, dtype=torch.bool); masks[:, 0, 2:6, 1:5] = True
    masks[0, 1, 1:3, 1:3] = True
    outputs = []
    for _ in range(3):
        outputs.append(dict(boxes=torch.rand(2, 4, requires_grad=True),
                            teacher_boxes=torch.rand(2, 4, requires_grad=True), teacher_valid=torch.tensor([True, False]),
                            object_score_logits=torch.randn(2, 1, requires_grad=True),
                            teacher_logits=torch.randn(2, 1, requires_grad=True),
                            memory=torch.randn(1, 16, 2, 2, requires_grad=True),
                            teacher_memory=torch.randn(1, 16, 2, 2, requires_grad=True),
                            obj_ptr=torch.randn(1, 16, 16, requires_grad=True),
                            teacher_ptr=torch.randn(1, 16, 16, requires_grad=True),
                            slot_valid=torch.tensor([[1., 1.] + [0.] * 14])))
    return outputs, masks


def test_every_v2_loss_term_and_gradient_is_reused():
    loss = NativeMaskV2Loss(); loss.mask_loss = MaskStub()
    outputs, targets = loss_inputs()
    actual = loss(outputs, targets)
    expected = BoxDistillationLoss(initial_memory_weight=2.)(outputs, targets)
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key] + (7 if key == 'core_loss' else 0), rtol=0., atol=0.)
    actual['core_loss'].backward()
    assert outputs[0]['boxes'].grad is None or not outputs[0]['boxes'].grad.any()
    assert outputs[-1]['boxes'].grad[0].abs().sum() > 0
    assert outputs[-1]['boxes'].grad[1].abs().sum() == 0
    for out in outputs:
        for key in ('teacher_boxes', 'teacher_logits', 'teacher_memory', 'teacher_ptr'):
            assert out[key].grad is None


def test_loss_rejects_silent_object_broadcasting():
    loss = NativeMaskV2Loss(); loss.mask_loss = MaskStub()
    outputs, targets = loss_inputs(); outputs[-1]['teacher_boxes'] = torch.rand(1, 4)
    with pytest.raises(ValueError, match='align exactly'): loss(outputs, targets)


def test_feature_projections_do_not_share_mutable_containers():
    tensor = torch.randn(1, 3, 4, 4)
    raw = {'sam2_backbone_out': dict(backbone_fpn=[SimpleNamespace(tensors=tensor)],
                                    vision_pos_enc=[tensor])}
    left, right = _copy_feature_containers(raw), _copy_feature_containers(raw)
    left['sam2_backbone_out']['backbone_fpn'][0].tensors = tensor + 1
    assert right['sam2_backbone_out']['backbone_fpn'][0].tensors is tensor
    assert raw['sam2_backbone_out']['backbone_fpn'][0].tensors is tensor


def test_exact_prompt_has_no_future_annotations_or_correction_clicks():
    masks = torch.zeros(2, 1, 8, 8); masks[:, :, 2:6, 2:6] = 1
    features = dict(gt_masks_per_frame={0: masks}, init_cond_frames=[0], transition_points=[],
                    frames_to_add_correction_pt=[0, 2], point_inputs_per_frame={2: 'future'},
                    mask_inputs_per_frame={2: 'future'})
    result = exact_box_prompts(features, 1008)
    assert set(result['point_inputs_per_frame']) == {0}
    assert not result['mask_inputs_per_frame'] and not result['frames_to_add_correction_pt']


def test_recipe_aligns_validated_v2_hyperparameters_and_losses():
    import inspect
    from hydra import compose, initialize_config_module
    from omegaconf import OmegaConf
    from training.model.mask_memory_v2 import MaskMemoryV2Distillation
    with initialize_config_module(config_module='training.configs', version_base=None):
        old = compose(config_name='sam3_multiplex/sam31_sav_box_v2_calibration_1008_16gpu')
        new = compose(config_name='sam3_multiplex/sam31_sav_native_mask_v2')
    for field in ('resolution', 'train_batch_size', 'num_frames', 'max_num_objects',
                  'base_lr', 'num_epochs', 'phases_per_epoch'):
        assert old.scratch[field] == new.scratch[field]
    assert OmegaConf.to_container(old.vos) == OmegaConf.to_container(new.vos)
    assert OmegaConf.to_container(old.trainer.optim) == OmegaConf.to_container(new.trainer.optim)
    for key in old.trainer.loss.all:
        if key != '_target_': assert old.trainer.loss.all[key] == new.trainer.loss.all[key]
    assert set(new.trainer.model) - {'_target_'} <= set(inspect.signature(MaskMemoryV2Distillation).parameters)
    assert new.trainer.model.clip_boxes == old.trainer.model.clip_boxes
    loss = NativeMaskV2Loss()
    assert loss.mask_loss.weight_dict['loss_class'] == 0
    assert loss.v2_loss.weights['loss_presence'] == 1


def test_mask_anchor_recipe_changes_only_source_initialization_batch_and_duration():
    from hydra import compose, initialize_config_module
    from omegaconf import OmegaConf
    with initialize_config_module(config_module='training.configs', version_base=None):
        old = compose(config_name='sam3_multiplex/sam31_sav_native_mask_v2')
        new = compose(config_name='sam3_multiplex/sam31_sav_native_mask_v2_mask_anchor')
    for field in ('vos', 'dataset'):
        assert OmegaConf.to_container(old[field]) == OmegaConf.to_container(new[field])
    for field in ('optim','loss','data','distributed','cuda'):
        assert OmegaConf.to_container(old.trainer[field]) == OmegaConf.to_container(new.trainer[field])
    assert new.scratch.train_batch_size * new.launcher.gpus_per_node * new.launcher.num_nodes == 16
    assert new.scratch.num_epochs == 3 and new.scratch.num_frames == 8
    assert new.scratch.resolution == old.scratch.resolution == 1008
    assert new.scratch.base_lr == old.scratch.base_lr
    assert new.trainer.model.reference_policy == 'previous_mask'
    assert new.trainer.model.student_checkpoint_path
    assert new.trainer.model.box_checkpoint_path is None and new.trainer.model.native_checkpoint_path is None


@pytest.mark.parametrize('source_kind', ['official', 'native', 'incomplete', 'changed_backbone'])
def test_native_teacher_source_is_strict_frozen_and_preserves_student(tmp_path,monkeypatch,source_kind):
    from training.model.mask_memory_v2 import MaskMemoryV2Distillation
    def tiny_native(self,*args,**kwargs):
        nn.Module.__init__(self)
        self.hidden_dim=16; self.image_size=1008; self.multiplex_count=16
        self.backbone=nn.Linear(16,16).requires_grad_(False)
        self.mask_branch=nn.Linear(16,16)
        with torch.no_grad():
            self.backbone.weight.fill_(.1); self.backbone.bias.zero_()
            self.mask_branch.weight.fill_(.2); self.mask_branch.bias.zero_()
    monkeypatch.setattr(SAM3MultiplexTrain,'__init__',tiny_native)
    source=shell()
    source.backbone=nn.Linear(16,16).requires_grad_(False)
    source.mask_branch=nn.Linear(16,16)
    with torch.no_grad():
        source.backbone.weight.fill_(.1); source.backbone.bias.zero_()
        source.mask_branch.weight.fill_(3.); source.mask_branch.bias.fill_(1.)
    student_path=tmp_path/'student.pt'
    state={'student.'+k:v.clone() for k,v in source.state_dict().items()}
    torch.save({'model':state},student_path)
    teacher_path=None
    if source_kind!='official':
        teacher_path=tmp_path/'teacher.pt'
        if source_kind=='incomplete': del state['student.mask_branch.bias']
        if source_kind=='changed_backbone': state['student.backbone.weight']=torch.ones(16,16)
        torch.save({'model':state},teacher_path)
    def build():
        return MaskMemoryV2Distillation('unused',None,student_checkpoint_path=student_path,
                                       teacher_checkpoint_path=teacher_path)
    if source_kind=='incomplete':
        with pytest.raises(ValueError,match='every native'): build()
        return
    if source_kind=='changed_backbone':
        with pytest.raises(ValueError,match='frozen teacher backbone'): build()
        return
    model=build()
    for name,value in source.state_dict().items():
        torch.testing.assert_close(model.student.state_dict()[name],value,rtol=0,atol=0)
    assert model.teacher.backbone is model.student.backbone
    assert not hasattr(model.teacher,'box_head') and not hasattr(model.teacher,'box_norm')
    expected=3. if source_kind=='native' else .2
    torch.testing.assert_close(model.teacher.mask_branch.weight,torch.full((16,16),expected))
    model.train()
    assert model.student.training and not model.teacher.training
    assert all(not p.requires_grad for p in model.teacher.parameters())
    assert all(p.requires_grad for p in model.student.box_head.parameters())
    assert model.teacher.mask_branch is not model.student.mask_branch


def test_self_teacher_config_only_changes_teacher_checkpoint_and_output(monkeypatch):
    from hydra import compose, initialize_config_module
    from omegaconf import OmegaConf
    from training.utils.train_utils import register_omegaconf_resolvers
    from omegaconf.basecontainer import BaseContainer
    monkeypatch.setattr(BaseContainer,'_resolvers',dict(BaseContainer._resolvers))
    # Earlier tests may register only a subset of the arithmetic resolvers.
    # Reset this test's isolated registry, preserving the caller's on teardown.
    OmegaConf.clear_resolvers()
    register_omegaconf_resolvers()
    with initialize_config_module(config_module='training.configs',version_base=None):
        old=compose(config_name='sam3_multiplex/sam31_sav_native_mask_v2_mask_anchor_headlr')
        new=compose(config_name='sam3_multiplex/sam31_sav_native_mask_v2_self_teacher')
    for field in ('optim','loss','data','distributed','cuda'):
        assert OmegaConf.to_container(old.trainer[field])==OmegaConf.to_container(new.trainer[field])
    old_model=OmegaConf.to_container(old.trainer.model,resolve=True)
    new_model=OmegaConf.to_container(new.trainer.model,resolve=True)
    assert new_model.pop('teacher_checkpoint_path')==new_model['student_checkpoint_path']
    assert old_model==new_model
    assert new.scratch.base_lr==old.scratch.base_lr
    assert new.scratch.box_head_lr==old.scratch.box_head_lr


def test_real_optimizer_assigns_prior_head_lr_to_exact_readout_parameters(monkeypatch):
    from hydra import compose, initialize_config_module
    from training.optimizer import construct_optimizer
    from training.utils.train_utils import register_omegaconf_resolvers
    from omegaconf import OmegaConf
    from omegaconf.basecontainer import BaseContainer
    monkeypatch.setattr(BaseContainer,'_resolvers',dict(BaseContainer._resolvers))
    OmegaConf.clear_resolvers()
    register_omegaconf_resolvers()
    with initialize_config_module(config_module='training.configs', version_base=None):
        old=compose(config_name='sam3_multiplex/sam31_sav_mask_box_headlr_16gpu')
        new=compose(config_name='sam3_multiplex/sam31_sav_native_mask_v2_mask_anchor_headlr')
    assert old.scratch.box_head_lr == new.scratch.box_head_lr == 1e-4
    model=nn.Module(); model.student=shell(); model.student.mask_branch=nn.Linear(16,16)
    optimizer=construct_optimizer(model,new.trainer.optim.optimizer,new.trainer.optim.options)
    groups={id(p):g for g in optimizer.optimizer.param_groups for p in g['params']}
    # fvcore's constant weight-decay scheduler uses a half-open [0,1) range.
    for where,ratio in ((0.,1.),(1.-1e-9,.1)):
        optimizer.step_schedulers(where,0)
        for name,p in model.named_parameters():
            readout=name.startswith(('student.box_head.','student.box_norm.'))
            assert groups[id(p)]['lr'] == pytest.approx((1e-4 if readout else 5e-7)*ratio)
            no_decay=name.endswith('bias') or name.startswith('student.box_norm.')
            assert groups[id(p)]['weight_decay'] == (0 if no_decay else .1)
