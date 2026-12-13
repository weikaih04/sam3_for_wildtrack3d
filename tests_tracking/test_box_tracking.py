from types import SimpleNamespace

import pytest
import torch
from torch import nn
from sam3.model.memory import SimpleMaskEncoder, SimpleFuser, CXBlock
from sam3.model.position_encoding import PositionEmbeddingSine
from sam3.model.multiplex_mask_decoder import MultiplexMaskDecoder
from sam3.sam.transformer import TwoWayTransformer
from sam3.sam.prompt_encoder import PositionEmbeddingRandom
from training.model.sam3_multiplex_train import _build_multiplex_transformer
from training.model.box_tracking.geometry import masks_to_boxes, aligned_giou
from training.model.box_tracking.tracker import MultiplexBoxTracker
from training.model.box_tracking.distillation import BoxDistillationLoss


def make_student():
    """Real released decoder/memory-attention architecture, small spatial grid, no ViT."""
    dim, m = 256, 16
    teacher = SimpleNamespace(image_size=56, multiplex_count=m, hidden_dim=dim,
        num_maskmem=3, max_obj_ptrs_in_encoder=4, backbone=nn.Identity(),
        transformer=_build_multiplex_transformer(4, use_rope_real=True),
        sam_mask_decoder=MultiplexMaskDecoder(transformer_dim=dim,
            transformer=TwoWayTransformer(depth=2, embedding_dim=dim, mlp_dim=2048, num_heads=8),
            multiplex_count=m, num_multimask_outputs=3, multimask_outputs_only=True,
            pred_obj_scores=True, pred_obj_scores_mlp=True),
        maskmem_backbone=SimpleMaskEncoder(out_dim=dim, mask_downsampler=nn.Identity(),
            fuser=SimpleFuser(CXBlock(dim), 2), position_encoding=PositionEmbeddingSine(dim)),
        obj_ptr_proj=nn.Linear(dim, dim), obj_ptr_tpos_proj=nn.Linear(dim, dim),
        no_obj_ptr_linear=nn.Linear(dim, dim), image_pe_layer=PositionEmbeddingRandom(dim//2),
        maskmem_tpos_enc=torch.randn(3,1,1,dim)*.02,
        no_obj_embed_spatial=torch.randn(m,dim)*.02,
        output_valid_embed=torch.randn(m,dim)*.02, output_invalid_embed=torch.randn(m,dim)*.02)
    return MultiplexBoxTracker(teacher), teacher


def test_box_geometry_empty_single_pixel_and_overlap():
    masks=torch.zeros(3,8,10,dtype=torch.bool)
    masks[0,2,3]=True; masks[1,1:5,2:7]=True
    boxes,valid=masks_to_boxes(masks)
    torch.testing.assert_close(boxes[0],torch.tensor([.3,.25,.4,.375]))
    assert valid.tolist()==[True,True,False] and boxes[2].sum()==0
    torch.testing.assert_close(aligned_giou(boxes[:2],boxes[:2]),torch.ones(2))


@pytest.mark.parametrize('objects',[2,17])
def test_real_multiplex_recurrence_gradients_and_mask_free_state(objects):
    torch.set_num_threads(2);torch.manual_seed(31)
    student,teacher=make_student()
    assert all(not any(x in k for x in ('output_upscaling','hypernetwork','mask_downsampler',
                                       'interactive_sam_mask_decoder')) for k in student.state_dict())
    torch.testing.assert_close(student.decoder.object_tokens.weight,teacher.sam_mask_decoder.mask_tokens.weight)
    state=student.new_state(objects,torch.device('cpu'),random_slots=True)
    initial=torch.tensor([.1,.2,.5,.6]).repeat(objects,1)
    f=torch.randn(3,256,4,4);p=torch.randn_like(f)
    outputs=[]
    for t in range(3):
        outputs.append(student.step_features(f[t:t+1],p[t:t+1],state,
                       initial_boxes=initial if t==0 else None))
    outputs[0]['memory'].retain_grad()
    # Loss on the last frame must propagate through the first frame's memory.
    loss=outputs[-1]['boxes'].square().mean()+outputs[-1]['object_score_logits'].square().mean()
    loss.backward()
    assert outputs[0]['memory'].grad is not None and outputs[0]['memory'].grad.abs().sum()>0
    for module in (student.decoder.box_head,student.memory_encoder.geometry_proj,student.memory_attention):
        grads=[p.grad for p in module.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads) and sum(g.abs().sum() for g in grads)>0
    assert outputs[-1]['boxes'].shape==(objects,4)
    assert state.mux.num_buckets==(1 if objects<=16 else 2)
    student.eval()
    with pytest.raises(ValueError,match='not allowed'):
        student.step_features(f[:1],p[:1],state,memory_boxes=initial)
    with torch.no_grad():
        for _ in range(8):student.step_features(f[:1],p[:1],state)
    assert len(state.entries)==4 and state.entries[0]['frame_idx']==0


def test_distillation_loss_empty_targets_and_teacher_detached():
    gt=torch.zeros(3,2,8,8,dtype=torch.bool);gt[0,:,1:4,1:4]=True
    outputs=[]
    for t in range(3):
        boxes=torch.tensor([[.1,.2,.4,.5]]*2,requires_grad=True)
        outputs.append(dict(boxes=boxes,object_score_logits=torch.zeros(2,1,requires_grad=True),
            teacher_boxes=boxes.detach().clone().requires_grad_(),teacher_valid=torch.zeros(2,dtype=torch.bool),
            teacher_logits=torch.zeros(2,1,requires_grad=True),memory=torch.ones(1,4,2,2,requires_grad=True),
            teacher_memory=torch.zeros(1,4,2,2,requires_grad=True),obj_ptr=torch.ones(1,16,4,requires_grad=True),
            teacher_ptr=torch.zeros(1,16,4,requires_grad=True),slot_valid=torch.tensor([[1.,1.]+[0.]*14])))
    losses=BoxDistillationLoss()(outputs,gt)
    assert all(torch.isfinite(x) for x in losses.values())
    assert losses['loss_box_gt']==0 and losses['loss_box_kd']==0 and losses['loss_giou']==0
    losses['core_loss'].backward()
    for o in outputs:
        assert all(o[k].grad is None for k in ('teacher_boxes','teacher_logits','teacher_memory','teacher_ptr'))
    assert outputs[-1]['obj_ptr'].grad[:,2:].abs().sum()==0


def test_initial_memory_distillation_is_optional_and_backpropagates():
    gt=torch.zeros(2,1,8,8,dtype=torch.bool);gt[:,0,1:4,1:4]=True
    outputs=[]
    for t in range(2):
        outputs.append(dict(
            boxes=torch.tensor([[.1,.2,.4,.5]],requires_grad=True),
            object_score_logits=torch.zeros(1,1,requires_grad=True),
            teacher_boxes=torch.tensor([[.1,.2,.4,.5]]), teacher_valid=torch.ones(1,dtype=torch.bool),
            teacher_logits=torch.zeros(1,1),
            memory=torch.ones(1,4,2,2,requires_grad=True),
            teacher_memory=torch.zeros(1,4,2,2),
            obj_ptr=torch.ones(1,1,4,requires_grad=True), teacher_ptr=torch.zeros(1,1,4),
            slot_valid=torch.ones(1,1)))
    loss=BoxDistillationLoss(initial_memory_weight=1.)(outputs,gt)
    assert loss['loss_initial_memory'] > 0
    loss['core_loss'].backward()
    assert outputs[0]['memory'].grad is not None and outputs[0]['memory'].grad.abs().sum()>0


def test_distillation_prompt_flags_match_requested_mode(monkeypatch):
    import training.model.box_tracking.distillation as module

    captured=[]
    class FakeTeacher(nn.Module):
        def __init__(self, **kwargs):
            captured.append(kwargs)
            self.image_size=56
            super().__init__()

    class FakeStudent(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

    monkeypatch.setattr(module, 'SAM3MultiplexTrain', FakeTeacher)
    monkeypatch.setattr(module, 'MultiplexBoxTracker', FakeStudent)
    module.MultiplexBoxDistillation(checkpoint_path='unused', distill_prompt='box')
    flags={k:captured[-1][k] for k in (
        'prob_to_use_pt_input_for_train', 'prob_to_use_box_input_for_train',
        'prob_to_use_pt_input_for_eval', 'prob_to_use_box_input_for_eval')}
    assert flags == {k:1.0 for k in flags}
    module.MultiplexBoxDistillation(checkpoint_path='unused', distill_prompt='mask')
    flags={k:captured[-1][k] for k in flags}
    assert flags == {k:0.0 for k in flags}


@pytest.mark.parametrize('recipe', ['sam31_sav_box_distill', 'sam31_sav_box_warmup'])
def test_standalone_hydra_box_recipe(recipe):
    import inspect
    from hydra import compose, initialize_config_module
    from training.model.box_tracking.distillation import MultiplexBoxDistillation
    with initialize_config_module(config_module='training.configs',version_base=None):
        cfg=compose(config_name='sam3_multiplex/'+recipe)
    assert set(cfg.trainer.model)-{'_target_'} <= set(inspect.signature(MultiplexBoxDistillation).parameters)
    assert set(cfg.trainer.loss.all)-{'_target_'} <= set(inspect.signature(BoxDistillationLoss).parameters)
    assert cfg.trainer.model.memory_source==('teacher' if recipe.endswith('warmup') else 'predicted')


def test_student_checkpoint_roundtrip_and_rejects_wrong_architecture(tmp_path):
    from training.model.box_tracking.checkpoint import export_student, restore_student_weights
    student,_=make_student();student.eval()
    path=tmp_path/'student.pt';export_student(student,path)
    saved=torch.load(path,weights_only=True)
    assert saved['trained'] is False and not any('teacher.' in k for k in saved['model'])
    weight=student.decoder.box_head.layers[0].weight
    original=weight.detach().clone()
    with torch.no_grad():weight.zero_()
    restore_student_weights(student,path)
    torch.testing.assert_close(weight,original)
    saved['architecture']['multiplex_count']=8;torch.save(saved,path)
    with pytest.raises(ValueError,match='architecture mismatch'):restore_student_weights(student,path)


def test_box_coordinates_retain_precision_under_autocast():
    student,_=make_student()
    state=student.new_state(1,torch.device('cpu'))
    tiny=torch.tensor([[.9900,.9900,.9910,.9910]])
    with torch.autocast('cpu',dtype=torch.bfloat16):
        muxed=student._mux_boxes(state.mux,tiny)
    assert muxed.dtype==torch.float32
    torch.testing.assert_close(state.mux.demux(muxed),tiny)
    assert (muxed[0,0,2:]-muxed[0,0,:2]>0).all()
