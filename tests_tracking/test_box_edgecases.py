"""Behavioral regressions for the mask-free tracker, using official small-grid modules."""
import pytest
import torch

from test_box_tracking import make_student
from training.model.box_tracking.geometry import aligned_giou
from sam3.model.sam3_tracker_utils import get_1d_sine_pe


@pytest.fixture
def student():
    torch.set_num_threads(2)
    torch.manual_seed(104)
    model, _ = make_student()
    return model


def test_subpixel_boxes_have_unit_self_giou_and_finite_gradient():
    # Normalized input boxes are allowed below one pixel at the backbone resolution.
    box = torch.tensor([[.5, .5, .5 + 1 / 4096, .5 + 1 / 4096]], requires_grad=True)
    giou = aligned_giou(box, box.detach())
    torch.testing.assert_close(giou, torch.ones_like(giou))
    (1 - giou).sum().backward()
    assert torch.isfinite(box.grad).all()


@pytest.mark.parametrize('max_pointers', [1, 2, 4])
def test_pointer_window_retains_conditioning_and_recent_frames_with_true_ages(student, max_pointers):
    student.max_obj_ptrs = max_pointers
    student.eval()
    state = student.new_state(1, torch.device('cpu'))
    features = torch.randn(7, 256, 4, 4)
    positions = torch.randn_like(features)
    boxes = torch.tensor([[.1, .2, .5, .6]])
    pointers = []
    captured = []
    handle = student.memory_attention.register_forward_pre_hook(
        lambda module, args, kwargs: captured.append(kwargs), with_kwargs=True)
    try:
        with torch.no_grad():
            for frame in range(7):
                out = student.step_features(features[frame:frame+1], positions[frame:frame+1], state,
                    initial_boxes=boxes if frame == 0 else None)
                pointers.append(out['obj_ptr'])
    finally:
        handle.remove()
    # Official teacher policy: initial conditioning pointer plus max_pointers-1 recent frames.
    actual = captured[-1]
    count = student.max_obj_ptrs * student.multiplex_count
    selected = [0] + list(range(5, 6 - max_pointers, -1))
    expected = torch.cat([pointers[index] for index in selected], 1).transpose(0, 1)
    torch.testing.assert_close(actual['memory'][-count:], expected)
    ages = torch.tensor([float(6 - index) for index in selected])
    expected_pos = student.obj_ptr_tpos_proj(get_1d_sine_pe(ages / max(max_pointers - 1, 1), dim=256))
    expected_pos = expected_pos.repeat_interleave(16, 0).unsqueeze(1)
    torch.testing.assert_close(actual['memory_pos'][-count:], expected_pos)
    assert state.entries[0]['frame_idx'] == 0  # initial spatial conditioning survives


def test_seventeenth_object_cannot_change_other_bucket_predictions(student):
    student.eval()
    features = torch.randn(3, 256, 4, 4)
    positions = torch.randn_like(features)
    initial = torch.tensor([[.1, .2, .4, .6]]).repeat(17, 1)
    changed = initial.clone()
    changed[16] = torch.tensor([.6, .6, .9, .9])
    results = []
    with torch.no_grad():
        for prompt in (initial, changed):
            state = student.new_state(17, torch.device('cpu'), object_ids=list(range(200, 217)))
            clip = []
            for frame in range(3):
                clip.append(student.step_features(features[frame:frame+1], positions[frame:frame+1], state,
                    initial_boxes=prompt if frame == 0 else None))
            assert state.mux.object_ids == list(range(200, 217))
            results.append(clip)
    for original, perturbed in zip(*results):
        torch.testing.assert_close(original['boxes'][:16], perturbed['boxes'][:16], atol=0, rtol=0)
        torch.testing.assert_close(original['object_score_logits'][:16], perturbed['object_score_logits'][:16], atol=0, rtol=0)
    assert not torch.equal(results[0][-1]['boxes'][16], results[1][-1]['boxes'][16])


@pytest.mark.parametrize('use_real_rope', [False, True])
def test_bfloat16_recurrence_occlusion_and_reappearance_backward(student, use_real_rope):
    from training.model.box_tracking.attention import TrainingRoPEAttention
    for module in student.memory_attention.modules():
        if isinstance(module, TrainingRoPEAttention):
            module.use_rope_real = use_real_rope
    state = student.new_state(17, torch.device('cpu'), random_slots=True)
    features = torch.randn(3, 256, 4, 4)
    positions = torch.randn_like(features)
    initial = torch.tensor([[.9900, .9900, .9910, .9910]]).repeat(17, 1)
    outputs = []
    with torch.autocast('cpu', dtype=torch.bfloat16):
        for frame in range(3):
            overrides = {} if frame == 0 else dict(memory_boxes=initial,
                memory_presence=torch.full((17, 1), float(frame == 2)))
            outputs.append(student.step_features(features[frame:frame+1], positions[frame:frame+1], state,
                initial_boxes=initial if frame == 0 else None, **overrides))
        loss = outputs[-1]['boxes'].sum() + outputs[-1]['object_score_logits'].float().square().mean()
    outputs[0]['memory'].retain_grad()
    loss.backward()
    assert all(torch.isfinite(out['memory']).all() for out in outputs)
    assert outputs[-1]['boxes'].dtype == torch.float32
    assert outputs[0]['memory'].grad is not None
    assert torch.isfinite(outputs[0]['memory'].grad).all()
    assert outputs[0]['memory'].grad.abs().sum() > 0
    gradients = [p.grad for p in student.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)


def test_absent_object_memory_ignores_its_box_coordinates(student):
    image = torch.randn(1, 256, 4, 4)
    state = student.new_state(2, torch.device('cpu'), random_slots=True)
    valid = state.mux.mux(torch.ones(2, 1)).squeeze(-1)
    presence = state.mux.mux(torch.tensor([[1.], [0.]])).squeeze(-1)
    boxes = torch.tensor([[.1, .1, .3, .4], [.2, .2, .4, .4]])
    changed = boxes.clone()
    changed[1] = torch.tensor([.5, .5, .9, .9])
    with torch.no_grad():
        a, _ = student.memory_encoder(image, student._mux_boxes(state.mux, boxes), presence, valid * 0, valid)
        b, _ = student.memory_encoder(image, student._mux_boxes(state.mux, changed), presence, valid * 0, valid)
    torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_real_decoder_tiny_predictions_survive_amp_demux(student):
    # A valid learned output near an image boundary must not become a zero-area box.
    with torch.no_grad():
        final = student.decoder.box_head.layers[-1]
        final.weight.zero_()
        final.bias.copy_(torch.logit(torch.tensor([.99, .99, .01, .01])))
    state = student.new_state(17, torch.device('cpu'), random_slots=True)
    image = torch.randn(1, 256, 4, 4)
    pos = torch.randn_like(image)
    initial = torch.tensor([[.1, .2, .4, .6]]).repeat(17, 1)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        output = student.step_features(image, pos, state, initial_boxes=initial)
    boxes = output['boxes']
    assert (boxes[:, 2:] > boxes[:, :2]).all(), 'AMP slot demux collapsed a positive-area decoder box'
    assert boxes.dtype == torch.float32


@pytest.mark.parametrize(('num_frames', 'denominator'), [(8, 7), (None, 15), (2, 1), (40, 15)])
def test_pointer_time_scale_matches_clip_length_or_streaming_fallback(student, num_frames, denominator):
    student.max_obj_ptrs = 16
    student.eval()
    frame_count = 8 if num_frames is None else min(num_frames, 8)
    state = student.new_state(17, torch.device('cpu'), num_frames=num_frames)
    features = torch.randn(frame_count, 256, 4, 4)
    positions = torch.randn_like(features)
    boxes = torch.tensor([[.1, .2, .5, .6]]).repeat(17, 1)
    captured = []
    handle = student.memory_attention.register_forward_pre_hook(
        lambda module, args, kwargs: captured.append(kwargs), with_kwargs=True)
    try:
        with torch.no_grad():
            for frame in range(frame_count):
                student.step_features(features[frame:frame+1], positions[frame:frame+1], state,
                    initial_boxes=boxes if frame == 0 else None)
    finally:
        handle.remove()
    assert len(captured) == frame_count - 1
    # Official _get_tpos_enc divides by min(total clip length, max pointers)-1.
    # Every stored frame fits: conditioning first, then newest-to-oldest nonconditioning.
    for frame, attention_inputs in enumerate(captured, start=1):
        ages = torch.tensor([float(frame)] + list(range(1, frame)))
        expected = student.obj_ptr_tpos_proj(get_1d_sine_pe(ages / denominator, dim=256))
        expected = expected.repeat_interleave(16, 0).unsqueeze(1).expand(-1, 2, -1)
        assert attention_inputs['num_obj_ptr_tokens'] == frame * 16
        torch.testing.assert_close(attention_inputs['memory_pos'][-frame*16:], expected)
        assert torch.isfinite(attention_inputs['memory_pos']).all()
        # The teacher temporal-v2 spatial encoding uses true conditioning age.
        conditioning_index = student.num_maskmem - frame - 1 if frame < student.num_maskmem else student.num_maskmem - 1
        initial_image_pos = positions[:1].flatten(2).permute(2, 0, 1)
        expected_initial_pos = initial_image_pos + student.maskmem_tpos_enc[conditioning_index]
        torch.testing.assert_close(attention_inputs['memory_image_pos'][:16], expected_initial_pos)


@pytest.mark.parametrize('num_frames', [1, 8])
def test_clip_track_passes_length_to_pointer_encoding(student, monkeypatch, num_frames):
    student.max_obj_ptrs = 16
    student.eval()
    features = torch.randn(num_frames, 256, 4, 4)
    positions = torch.randn_like(features)
    # Omit only the huge frozen ViT; run real tracking, decoder and attention.
    monkeypatch.setattr(student, 'encode_images', lambda images: (features, positions))
    initial = torch.tensor([[.1, .2, .5, .6]])
    captured = []
    handle = student.memory_attention.register_forward_pre_hook(
        lambda module, args, kwargs: captured.append(kwargs), with_kwargs=True)
    try:
        results = student.track(torch.zeros(num_frames, 3, 56, 56), initial, object_ids=[91])
    finally:
        handle.remove()
    assert len(results) == num_frames
    assert all(result['object_ids'] == [91] for result in results)
    torch.testing.assert_close(results[0]['boxes'], initial)
    assert len(captured) == num_frames - 1
    if num_frames == 1:
        assert torch.isfinite(results[0]['boxes']).all()
        assert results[0]['scores'].item() == 1
    else:
        expected = student.obj_ptr_tpos_proj(get_1d_sine_pe(torch.tensor([1. / 7]), dim=256))
        expected = expected.repeat_interleave(16, 0).unsqueeze(1)
        torch.testing.assert_close(captured[0]['memory_pos'][-16:], expected)
