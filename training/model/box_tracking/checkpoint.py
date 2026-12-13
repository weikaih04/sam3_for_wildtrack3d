"""Student-only checkpoint: no teacher, mask decoder or mask encoder dependency at inference."""
import torch

STUDENT_FORMAT = "sam31_multiplex_box_v2"
ALIGNED_STUDENT_FORMAT = "sam31_multiplex_box_v3"


def student_architecture(student):
    options = dict(image_size=student.image_size, multiplex_count=student.multiplex_count,
                   num_maskmem=student.num_maskmem, use_rope_real=student.use_rope_real)
    if getattr(student, 'box_variant', 'legacy_v2') != 'legacy_v2':
        options['box_variant'] = student.box_variant
    # Omit the false default to keep existing v2/v3 checkpoint metadata
    # byte-for-byte compatible.  True is an explicit inference/training mode.
    if getattr(student, 'clip_boxes', False):
        options['clip_boxes'] = True
    return options


def student_format(student):
    return ALIGNED_STUDENT_FORMAT if getattr(student, 'box_variant', 'legacy_v2') == 'detector_rect_v3' else STUDENT_FORMAT


def export_student(student, path, *, trained=False):
    state = student.state_dict()
    forbidden = ('teacher.', 'output_upscaling', 'hypernetwork', 'mask_downsampler', 'interactive_sam_mask_decoder')
    if any(any(s in k for s in forbidden) for k in state):
        raise ValueError('Mask/teacher weights found in student export')
    torch.save(dict(format=student_format(student), trained=trained,
                    architecture=student_architecture(student),
                    model={k:v.detach().cpu() for k,v in state.items()}), path)


def restore_student_weights(student, path, *, preserve_backbone=False):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('format') != student_format(student):
        raise ValueError('Expected a matching v2/v3 box student checkpoint (v1 is unsupported)')
    expected = student_architecture(student)
    if checkpoint['architecture'] != expected:
        raise ValueError('Student checkpoint architecture mismatch')
    if not preserve_backbone:
        student.load_state_dict(checkpoint['model'], strict=True)
        return
    skip_resolution_buffers = set()
    if preserve_backbone:
        current = student.state_dict()
        for name, tensor in current.items():
            if not name.startswith('backbone.'):
                continue
            candidate = checkpoint['model'].get(name)
            if name.endswith('freqs_cis'):
                # RoPE comes from the newly constructed image grid. Preserve it
                # when loading an explicitly migrated checkpoint; architecture
                # metadata must already match.
                skip_resolution_buffers.add(name)
                continue
            if candidate is None or not torch.equal(tensor.detach().cpu(), candidate):
                raise ValueError(f'Student backbone differs from frozen mask teacher: {name}')
    model_state = {k: v for k, v in checkpoint['model'].items() if k not in skip_resolution_buffers}
    missing, unexpected = student.load_state_dict(model_state, strict=False)
    if set(missing) != skip_resolution_buffers or unexpected:
        raise ValueError(f'Unexpected student checkpoint mismatch: missing={missing}, unexpected={unexpected}')


def load_student(path, device='cpu'):
    from training.model.sam3_multiplex_train import SAM3MultiplexTrain
    from .tracker import MultiplexBoxTracker
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('format') not in (STUDENT_FORMAT, ALIGNED_STUDENT_FORMAT):
        raise ValueError('Expected a matching v2/v3 box student checkpoint (v1 is unsupported)')
    # Construct architecture only; no mask teacher checkpoint is required or loaded.
    architecture = dict(checkpoint['architecture'])
    variant = architecture.pop('box_variant', 'legacy_v2')
    clip_boxes = bool(architecture.pop('clip_boxes', False))
    if (checkpoint['format'] == ALIGNED_STUDENT_FORMAT) != (variant == 'detector_rect_v3'):
        raise ValueError('Student format and architecture variant disagree')
    template = SAM3MultiplexTrain(**architecture, freeze_image_encoder=True)
    tracker_kwargs = dict(share_backbone=True)
    if clip_boxes:
        tracker_kwargs['clip_boxes'] = True
    if variant == 'legacy_v2':
        student = MultiplexBoxTracker(template, **tracker_kwargs)
    else:
        tracker_kwargs['box_variant'] = variant
        student = MultiplexBoxTracker(template, **tracker_kwargs)
    del template
    student.load_state_dict(checkpoint['model'], strict=True)
    return student.to(device).eval()
