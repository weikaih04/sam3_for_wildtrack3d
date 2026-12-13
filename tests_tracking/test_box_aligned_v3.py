from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from sam3.model.memory import SimpleMaskDownSampler
from sam3.model.model_misc import MLP, inverse_sigmoid
from sam3.model.box_ops import box_cxcywh_to_xyxy
from training.model.box_tracking.aligned_modules import RectangleMemoryEncoder, DetectorReferenceBoxDecoder
from training.model.box_tracking.tracker import MultiplexBoxTracker
from training.model.box_tracking.checkpoint import export_student, restore_student_weights
from test_box_tracking import make_student


def make_aligned():
    torch.set_num_threads(2)
    _, teacher = make_student()
    teacher.maskmem_backbone.mask_downsampler = SimpleMaskDownSampler(
        kernel_size=3,stride=2,padding=1,multiplex_count=16,starting_out_chan=4,
        input_channel_multiplier=2,interpol_size=[64,64])
    teacher.apply_sigmoid_to_mask_logits_for_mem_enc=True
    teacher.condition_as_mask_input=True
    teacher.non_overlap_masks_for_mem_enc=False
    teacher.sigmoid_scale_for_mem_enc=2.
    teacher.sigmoid_bias_for_mem_enc=-1.
    teacher.condition_as_mask_input_fg=1.
    teacher.condition_as_mask_input_bg=0.
    return MultiplexBoxTracker(teacher,box_variant='detector_rect_v3'),teacher


def test_rectangle_encoder_copies_all_downsampler_weights_and_official_packing():
    model,t=make_aligned();enc=model.memory_encoder
    for a,b in zip(enc.box_downsampler.parameters(),t.maskmem_backbone.mask_downsampler.parameters()):
        torch.testing.assert_close(a,b);assert a.data_ptr()!=b.data_ptr()
    boxes=torch.tensor([.2,.2,.8,.8]).repeat(1,16,1)
    valid=torch.zeros(1,16);valid[:,:2]=1
    presence=valid.clone();presence[:,1]=0
    cond=valid.clone()
    packed=enc.rasterize(boxes,presence,cond,valid)
    assert packed.shape==(1,32,56,56)
    assert packed[0,0,28,28]>.99 and packed[0,0,0,0]<-.99
    assert (packed[0,1]==-1).all() # valid absent object is background, not padding
    assert (packed[0,2:16]==0).all()
    assert (packed[0,16:18]==1).all() and (packed[0,18:]==0).all()
    image=torch.randn(1,256,4,4)
    actual,pos=enc(image,boxes,presence,cond,valid)
    reference=t.maskmem_backbone(image,packed,skip_mask_sigmoid=True)
    torch.testing.assert_close(actual,reference['vision_features'])
    torch.testing.assert_close(pos,reference['vision_pos_enc'][0])


def test_rectangle_presence_and_padding_block_geometry_and_gradients():
    model,_=make_aligned();enc=model.memory_encoder
    boxes=torch.tensor([.2,.2,.8,.8]).repeat(1,16,1).requires_grad_()
    valid=torch.zeros(1,16);valid[:,:2]=1
    presence=valid.clone();presence[:,1]=0
    packed=enc.rasterize(boxes,presence,valid,valid)
    packed[:,:,:20,:20].sum().backward()
    assert torch.isfinite(boxes.grad).all() and boxes.grad[:,0].abs().sum()>0
    assert boxes.grad[:,1:].abs().sum()==0


def test_detector_head_load_and_decoding_match_official_equation(tmp_path):
    model,_=make_aligned();dec=model.decoder
    head=MLP(256,256,4,3);norm=nn.LayerNorm(256)
    state={**{'detector.transformer.decoder.bbox_embed.'+k:v for k,v in head.state_dict().items()},
           **{'detector.transformer.decoder.norm.'+k:v for k,v in norm.state_dict().items()}}
    path=tmp_path/'detector.pt';torch.save(state,path);dec.load_detector(path)
    tokens=torch.randn(1,16,256)
    refs=torch.rand(1,16,4)*.8+.1
    actual=dec._predict_boxes(tokens,refs)
    expected=box_cxcywh_to_xyxy((inverse_sigmoid(refs)+head(norm(tokens))).sigmoid())
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    nn.init.zeros_(dec.box_head.layers[-1].weight);nn.init.zeros_(dec.box_head.layers[-1].bias)
    refs[:]=torch.tensor([.9,.9,.6,.6])
    actual=dec._predict_boxes(tokens,refs)
    torch.testing.assert_close(actual,box_cxcywh_to_xyxy(refs))
    assert actual[...,2:].max()>1 # official cxcywh decoding must not clip xyxy
    with pytest.raises(ValueError,match='reference'):
        dec._predict_boxes(tokens)
    torch.save({},path)
    with pytest.raises(ValueError,match='Missing official detector'):
        dec.load_detector(path)


def test_optional_box_clipping_is_applied_before_recurrent_memory():
    model,_=make_aligned();model.clip_boxes=True

    class FixedDecoder(nn.Module):
        def forward(self, features, pe, extra, reference_boxes=None):
            buckets, slots, dim = extra.shape
            boxes = extra.new_tensor([-.2, -.3, 1.2, 1.4]).expand(buckets, slots, 4)
            # Keep the reference-update path active; this test targets
            # clipping, while absence-anchor retention is covered separately.
            logits = extra.new_ones(buckets, slots, 1)
            tokens = extra.new_zeros(buckets, slots, dim)
            return dict(boxes=boxes, object_score_logits=logits, tokens=tokens)

    model.decoder=FixedDecoder()
    state=model.new_state(1,'cpu',num_frames=2)
    frames=torch.randn(2,256,4,4)
    initial=torch.tensor([[.1,.2,.5,.6]])
    model.step_features(frames[:1],frames[:1],state,initial_boxes=initial)
    out=model.step_features(frames[1:],frames[1:],state)
    torch.testing.assert_close(out['boxes'],torch.zeros_like(out['boxes'])+torch.tensor([0.,0.,1.,1.]))
    torch.testing.assert_close(state.reference_boxes,torch.tensor([[.5,.5,1.,1.]]))


def test_detector_reference_is_held_during_absence():
    model,_=make_aligned()

    class FixedDecoder(nn.Module):
        def __init__(self):
            super().__init__(); self.calls=0
        def forward(self, features, pe, extra, reference_boxes=None):
            buckets, slots, dim = extra.shape
            self.calls += 1
            boxes = extra.new_tensor([.7,.7,.9,.9]).expand(buckets, slots, 4)
            logits = extra.new_ones(buckets, slots, 1) if self.calls == 1 else extra.new_zeros(buckets, slots, 1)
            tokens = extra.new_zeros(buckets, slots, dim)
            return dict(boxes=boxes, object_score_logits=logits, tokens=tokens)

    model.decoder=FixedDecoder()
    state=model.new_state(1,'cpu',num_frames=2)
    frames=torch.randn(2,256,4,4)
    initial=torch.tensor([[.1,.2,.5,.6]])
    model.step_features(frames[:1],frames[:1],state,initial_boxes=initial)
    out=model.step_features(frames[1:],frames[1:],state)
    torch.testing.assert_close(out['boxes'],torch.tensor([[.7,.7,.9,.9]]))
    torch.testing.assert_close(state.reference_boxes,initial.new_tensor([[.3,.4,.4,.4]]))


@pytest.mark.parametrize('objects',[2,17])
def test_v3_recurrence_references_gradients_and_export(objects,tmp_path):
    model,t=make_aligned();model.train()
    state=model.new_state(objects,'cpu',num_frames=3)
    boxes=torch.tensor([.2,.2,.6,.6]).repeat(objects,1)
    frames=torch.randn(3,256,4,4)
    outputs=[]
    for i in range(3):
        with torch.autocast('cpu',dtype=torch.bfloat16):
            out=model.step_features(frames[i:i+1],frames[i:i+1],state,initial_boxes=boxes if i==0 else None)
        outputs.append(out)
        assert not state.reference_boxes.requires_grad
    assert state.mux.num_buckets==(1 if objects<=16 else 2)
    loss=outputs[-1]['boxes'].square().sum()+outputs[-1]['memory'].square().mean()
    loss.backward()
    for part in (model.decoder.box_head,model.memory_encoder.box_downsampler,model.memory_attention):
        grads=[p.grad for p in part.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads) and sum(g.abs().sum() for g in grads)>0
    p=tmp_path/'v3.pt';export_student(model,p)
    checkpoint=torch.load(p,weights_only=True)
    assert checkpoint['format']=='sam31_multiplex_box_v3'
    assert checkpoint['architecture']['box_variant']=='detector_rect_v3'
    assert not any('geometry_proj' in k or 'mask_downsampler' in k or 'output_upscaling' in k for k in checkpoint['model'])
    restored,_=make_aligned();restore_student_weights(restored,p)
    for k,v in model.state_dict().items():torch.testing.assert_close(v,restored.state_dict()[k])
    legacy,_=make_student()
    with pytest.raises(ValueError):restore_student_weights(legacy,p)
