"""CPU contract checks against official builders; no giant backbone is allocated."""
from contextlib import nullcontext

import pytest
import torch
from torch import nn

import sam3.model_builder as official
import sam3.model.decoder as decoder
import training.model.sam3_multiplex_train as training
from training.model.box_tracking.attention import TrainingRoPEAttention


def _record(name):
    def build(*args, **kwargs):
        return (name, args, kwargs)
    return build


@pytest.mark.parametrize('image_size', [672, 1008])
def test_memory_builder_matches_official_except_resolution(monkeypatch, image_size):
    for name in ('PositionEmbeddingSine', 'SimpleMaskDownSampler', 'CXBlock', 'SimpleFuser', 'SimpleMaskEncoder'):
        monkeypatch.setattr(official, name, _record(name))
        monkeypatch.setattr(training, name, _record(name))
    expected = official._create_multiplex_maskmem_backbone(16)
    expected[2]['position_encoding'][2]['precompute_resolution'] = image_size
    expected[2]['mask_downsampler'][2]['interpol_size'] = [image_size * 8 // 7] * 2
    actual = training._build_multiplex_maskmem_backbone(16, image_size, [image_size * 8 // 7] * 2)
    assert actual == expected


@pytest.mark.parametrize('image_size', [672, 1008])
def test_backbone_builder_matches_official_except_resolution(monkeypatch, image_size):
    for name in ('PositionEmbeddingSine', 'ViT', 'Sam3TriViTDetNeck'):
        monkeypatch.setattr(official, name, _record(name))
        monkeypatch.setattr(training, name, _record(name))
    expected = official._create_multiplex_tri_backbone(use_rope_real=True)
    expected[2]['position_encoding'][2]['precompute_resolution'] = image_size
    expected[2]['trunk'][2]['img_size'] = image_size
    assert training._build_multiplex_tri_backbone(image_size, use_rope_real=True) == expected


def test_transformer_builder_identical_at_official_resolution(monkeypatch):
    names = ('SimpleRoPEAttention', 'DecoupledTransformerDecoderLayerv2',
             'TransformerEncoderDecoupledCrossAttention', 'TransformerWrapper')
    for name in names:
        monkeypatch.setattr(official, name, _record(name))
        monkeypatch.setattr(training, name, _record(name))
    assert training._build_multiplex_transformer(use_rope_real=True) == official._create_multiplex_transformer(use_rope_real=True)


@pytest.mark.parametrize('real_rope', [False, True])
@pytest.mark.parametrize('buckets', [1, 2])
@pytest.mark.parametrize('pointers', [0, 16])
def test_training_attention_eval_matches_official_and_has_gradients(monkeypatch, real_rope, buckets, pointers):
    # Official code forces FLASH_ATTENTION; permit CPU math without changing its
    # rotary transform, pointer exclusion, broadcasting, or attention equations.
    monkeypatch.setattr(decoder, 'sdpa_kernel', lambda *_: nullcontext())
    torch.manual_seed(129)
    source = decoder.SimpleRoPEAttention(32, 4, .1, rope_k_repeat=True,
                                         feat_sizes=(2, 2), use_rope_real=real_rope).eval()
    target = TrainingRoPEAttention(source).eval()
    q = torch.randn(buckets, 4, 32, requires_grad=True)
    k = torch.randn(buckets, 8+pointers, 32, requires_grad=True)
    # The student supports broadcast values; compare to explicit official expansion.
    v = torch.randn(1, 8+pointers, 32, requires_grad=True)
    with torch.no_grad():
        expected = source(q.detach().clone(), k.detach().clone(), v.detach().expand(buckets, -1, -1).clone(), pointers)
    k_before = k.detach().clone()
    actual = target(q, k, v, pointers)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(k, k_before)
    actual.square().mean().backward()
    for value in (q, k, v):
        assert value.grad is not None and torch.isfinite(value.grad).all()
        assert value.grad.abs().sum() > 0


@pytest.mark.parametrize('tracker_first', [False, True])
def test_checkpoint_remap_prefers_tracker_and_falls_back_to_detector(tmp_path, tracker_first):
    model = nn.Module()
    model.backbone = nn.Linear(2, 2, bias=False)
    model.head = nn.Linear(2, 1, bias=False)
    tracker = [('tracker.model.backbone.weight', torch.full((2, 2), 3.)),
               ('tracker.model.head.weight', torch.full((1, 2), 5.))]
    detector = [('detector.backbone.weight', torch.full((2, 2), 7.)),
                ('detector.unused', torch.ones(1))]
    path = tmp_path / 'checkpoint.pt'
    torch.save({'model': dict(tracker+detector if tracker_first else detector+tracker)}, path)
    training.SAM3MultiplexTrain._load_sam3_checkpoint(model, str(path))
    torch.testing.assert_close(model.backbone.weight, torch.full((2, 2), 3.))
    torch.testing.assert_close(model.head.weight, torch.full((1, 2), 5.))
    torch.save({'model': dict(detector+[tracker[1]])}, path)
    training.SAM3MultiplexTrain._load_sam3_checkpoint(model, str(path))
    torch.testing.assert_close(model.backbone.weight, torch.full((2, 2), 7.))


def test_checkpoint_rejects_missing_learned_weights(tmp_path):
    model = nn.Linear(2, 2)
    path = tmp_path / 'incomplete.pt'
    torch.save({'weight': torch.ones(2, 2)}, path)
    with pytest.raises(ValueError, match='missing learned parameters'):
        training.SAM3MultiplexTrain._load_sam3_checkpoint(model, str(path))


def test_unimplemented_spatial_dropout_fails_before_model_allocation(monkeypatch):
    def forbid_allocation(*args, **kwargs):
        pytest.fail('Unsupported dropout must be rejected before allocating model components')
    for name in ('_build_multiplex_maskmem_backbone', '_build_multiplex_transformer',
                 '_build_multiplex_tri_backbone'):
        monkeypatch.setattr(training, name, forbid_allocation)
    with pytest.raises(ValueError, match='not implemented'):
        training.SAM3MultiplexTrain(prob_to_dropout_spatial_mem=.25)


class _FixedTokenTransformer(nn.Module):
    def __init__(self, tokens):
        super().__init__()
        self.register_buffer('tokens', tokens)

    def forward(self, features, image_pe, tokens):
        return self.tokens.expand(features.shape[0], -1, -1), features


def test_box_decoder_selects_official_best_iou_hypothesis_without_masks():
    from types import SimpleNamespace
    from training.model.box_tracking.modules import MultiplexBoxDecoder

    # Released separate-attribute layout: [presence M, IoU M, masks M*3].
    m, d, hypotheses = 2, 32, 3
    hs = torch.randn(1, m*(2+hypotheses), d)
    hs[0, m:2*m, :3] = torch.tensor([[.1, .3, .9], [.8, .2, .1]])
    quality = nn.Linear(d, hypotheses, bias=False)
    with torch.no_grad():
        quality.weight.zero_()
        quality.weight[:, :hypotheses] = torch.eye(hypotheses)
    source = SimpleNamespace(decode_mask_attribute_with_shared_tokens=False,
        decode_mask_with_shared_tokens=False, pred_obj_scores=True,
        multiplex_count=m, num_mask_output_per_object=hypotheses,
        transformer_dim=d, transformer=_FixedTokenTransformer(hs),
        obj_score_token=nn.Embedding(m, d), iou_token=nn.Embedding(m, d),
        mask_tokens=nn.Embedding(m*hypotheses, d), pred_obj_score_head=nn.Linear(d, 1),
        iou_prediction_head=quality, multimask_outputs_only=True,
        use_multimask_token_for_obj_ptr=True)
    model = MultiplexBoxDecoder(source)
    assert model.quality_head is not source.iou_prediction_head
    assert all(not parameter.requires_grad for parameter in model.quality_head.parameters())
    torch.testing.assert_close(model.quality_head.weight, source.iou_prediction_head.weight)
    out = model(torch.randn(1, d, 2, 2), torch.randn(1, d, 2, 2), torch.zeros(1, m, d))
    all_hypotheses = hs[:, 2*m:].reshape(1, m, hypotheses, d)
    expected = torch.stack([all_hypotheses[0, 0, 2], all_hypotheses[0, 1, 0]])[None]
    torch.testing.assert_close(out['tokens'], expected)
    torch.testing.assert_close(out['object_score_logits'], source.pred_obj_score_head(hs[:, :m]))
    # The quality branch selects existing hypotheses; no raster/mask modules needed.
    assert not any('mask_downsampler' in name or 'output_upscaling' in name
                   for name, _ in model.named_modules())


class _CaptureMemoryAttention(nn.Module):
    def forward(self, **kwargs):
        self.inputs = kwargs
        return {'memory': kwargs['src']}


def _minimal_memory_tracker():
    from training.model.box_tracking.tracker import MultiplexBoxTracker
    model = MultiplexBoxTracker.__new__(MultiplexBoxTracker)
    nn.Module.__init__(model)
    model.hidden_dim = 4
    model.num_maskmem = 7
    model.max_obj_ptrs = 16
    model.multiplex_count = 1
    model.maskmem_tpos_enc = nn.Parameter(torch.arange(7.).reshape(7, 1, 1, 1).expand(-1, 1, 1, 4).clone())
    model.obj_ptr_tpos_proj = nn.Identity()
    model.memory_attention = _CaptureMemoryAttention()
    return model


@pytest.mark.parametrize('age', [1, 2, 6, 7, 12])
def test_initial_memory_uses_official_dynamic_conditioning_temporal_index(age):
    from types import SimpleNamespace
    model = _minimal_memory_tracker()
    grid = torch.zeros(1, 4, 1, 1)
    entry = dict(frame_idx=0, memory=grid, pos=grid, image=grid,
                 image_pos=grid, ptr=torch.zeros(1, 1, 4))
    state = SimpleNamespace(mux=SimpleNamespace(num_buckets=1), entries=[entry],
                            frame_idx=age, num_frames=None)
    model._fuse_memory(grid, grid, state)
    # Official selected conditioning frames use their age as t_pos. With v2,
    # in-range indices count down; only out-of-range ages use the last embedding.
    expected_index = 7-age-1 if 0 < age < 7 else 6
    torch.testing.assert_close(model.memory_attention.inputs['memory_pos'][0],
                                torch.full((1, 4), float(expected_index)))


@pytest.mark.parametrize('initial', [False, True])
def test_pointer_and_spatial_absence_use_official_strict_threshold(initial):
    from types import SimpleNamespace
    from sam3.model.multiplex_utils import MultiplexController
    from training.model.box_tracking.tracker import MultiplexBoxTracker

    class FixedDecoder(nn.Module):
        def forward(self, features, pe, extra):
            return dict(boxes=torch.tensor([.2, .2, .6, .6]).repeat(1, 16, 1),
                        object_score_logits=mux.mux(torch.tensor([[.249], [.25], [.251]])),
                        tokens=torch.ones(1, 16, 4))

    class EmptyMemory(nn.Module):
        def forward(self, image, boxes, presence, conditioning, valid):
            self.presence = presence
            return torch.zeros(1, 4, 1, 1), torch.zeros(1, 4, 1, 1)

    class ImagePE(nn.Module):
        def forward(self, shape):
            return torch.zeros(4, *shape)

    model = MultiplexBoxTracker.__new__(MultiplexBoxTracker)
    nn.Module.__init__(model)
    model.object_score_logit_threshold = .25
    model.num_maskmem = 7
    model.max_obj_ptrs = 16
    model.multiplex_count = 16
    model.output_valid_embed = nn.Parameter(torch.zeros(16, 4))
    model.output_invalid_embed = nn.Parameter(torch.zeros(16, 4))
    model.no_obj_embed_spatial = nn.Parameter(torch.ones(16, 4))
    model.obj_ptr_proj = nn.Identity()
    model.no_obj_ptr_linear = nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        model.no_obj_ptr_linear.weight.copy_(torch.eye(4)*10)
    model.box_variant = "legacy_v2"
    model.memory_encoder = EmptyMemory()
    model.image_pe_layer = ImagePE()
    model.decoder = FixedDecoder()
    model._fuse_memory = lambda image, pos, state: image
    mux = MultiplexController(multiplex_count=16, eval_multiplex_count=16).get_state(
        3, device=torch.device('cpu'), dtype=torch.float32, random=False)
    state = SimpleNamespace(mux=mux, entries=[], frame_idx=0 if initial else 1, num_frames=8)
    out = model.step_features(torch.zeros(1, 4, 1, 1), torch.zeros(1, 4, 1, 1), state,
        initial_boxes=torch.tensor([[.2, .2, .6, .6]]*3) if initial else None)
    # Equality is absent: official uses '>', not '>=' or sigmoid blending.
    torch.testing.assert_close(mux.demux(out['obj_ptr']),
                                torch.ones(3, 4) if initial else torch.tensor([[10.]*4, [10.]*4, [1.]*4]))
    torch.testing.assert_close(mux.demux(model.memory_encoder.presence[..., None]),
                                torch.ones(3, 1) if initial else torch.tensor([[0.], [0.], [1.]]))
    # Two absent real objects + thirteen padded slots contribute no-object memory.
    torch.testing.assert_close(out['memory'], torch.full((1, 4, 1, 1), 13. if initial else 15.))


@pytest.mark.parametrize('num_frames,denominator', [(8, 7), (32, 15), (None, 15)])
def test_pointer_order_and_known_clip_normalization_match_official(num_frames, denominator):
    from types import SimpleNamespace
    from sam3.model.sam3_tracker_utils import get_1d_sine_pe
    model = _minimal_memory_tracker()
    grid = torch.zeros(1, 4, 1, 1)
    entries = [dict(frame_idx=t, memory=grid, pos=grid, image=grid,
                    image_pos=grid, ptr=torch.full((1, 1, 4), float(t))) for t in range(4)]
    state = SimpleNamespace(mux=SimpleNamespace(num_buckets=1), entries=entries,
                            frame_idx=4, num_frames=num_frames)
    model._fuse_memory(grid, grid, state)
    captured = model.memory_attention.inputs
    # Official: conditioning pointer first, then latest nonconditioning pointers.
    torch.testing.assert_close(captured['memory'][-4:, 0, 0], torch.tensor([0., 3., 2., 1.]))
    expected = get_1d_sine_pe(torch.tensor([4., 1., 2., 3.])/denominator, dim=4)
    torch.testing.assert_close(captured['memory_pos'][-4:, 0], expected)
