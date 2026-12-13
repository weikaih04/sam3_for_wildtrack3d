"""Mask-free student. Streaming API consumes images and initial normalized boxes only."""
from copy import deepcopy
from dataclasses import dataclass, field

import torch
from torch import nn

from sam3.model.data_misc import NestedTensor
from sam3.model.multiplex_utils import MultiplexController
from sam3.model.sam3_tracker_utils import get_1d_sine_pe
from .geometry import valid_boxes
from .attention import enable_training_attention
from .modules import BoxMemoryEncoder, MultiplexBoxDecoder


@dataclass
class BoxTrackState:
    mux: object
    entries: list = field(default_factory=list)
    frame_idx: int = 0
    num_frames: int | None = None
    reference_boxes: torch.Tensor | None = None


class MultiplexBoxTracker(nn.Module):
    def __init__(self, mask_teacher, share_backbone=False, box_variant="legacy_v2",
                 clip_boxes=False):
        if box_variant not in ("legacy_v2", "detector_rect_v3"):
            raise ValueError("Unsupported box variant")
        super().__init__()
        t = mask_teacher
        self.box_variant = box_variant
        # Detector-style box refinement should keep its last valid anchor
        # through temporary absences.  This is part of the default v3
        # inference contract; the legacy decoder has no reference anchor.
        self.hold_reference_on_absence = box_variant == "detector_rect_v3"
        # The released detector decoder intentionally leaves xyxy coordinates
        # unclipped.  Keep that behavior by default; this opt-in ablation clips
        # image-space boxes before they are written to memory/references.
        self.clip_boxes = bool(clip_boxes)
        self.image_size = t.image_size
        self.multiplex_count = t.multiplex_count
        self.num_maskmem = t.num_maskmem
        self.max_obj_ptrs = t.max_obj_ptrs_in_encoder
        self.register_buffer("object_score_logit_threshold", torch.tensor(
            float(getattr(t, "object_score_logit_threshold", 0.0))))
        if self.num_maskmem < 2:
            raise ValueError('Box tracking requires initial and recurrent memory')
        self.backbone = t.backbone if share_backbone else deepcopy(t.backbone)
        self.backbone.requires_grad_(False)
        self.memory_attention = deepcopy(t.transformer.encoder)
        enable_training_attention(self.memory_attention)
        self.decoder = MultiplexBoxDecoder(t.sam_mask_decoder)
        self.memory_encoder = BoxMemoryEncoder(t.maskmem_backbone, t.multiplex_count, t.hidden_dim)
        if box_variant == "detector_rect_v3":
            from .aligned_modules import DetectorReferenceBoxDecoder, RectangleMemoryEncoder
            self.decoder = DetectorReferenceBoxDecoder(t.sam_mask_decoder)
            self.memory_encoder = RectangleMemoryEncoder(t)
        self.obj_ptr_proj = deepcopy(t.obj_ptr_proj)
        self.obj_ptr_tpos_proj = deepcopy(t.obj_ptr_tpos_proj)
        self.no_obj_ptr_linear = deepcopy(t.no_obj_ptr_linear)
        self.image_pe_layer = deepcopy(t.image_pe_layer)
        for name in ('maskmem_tpos_enc', 'no_obj_embed_spatial', 'output_valid_embed', 'output_invalid_embed'):
            setattr(self, name, nn.Parameter(getattr(t, name).detach().clone()))
        self.hidden_dim = t.hidden_dim
        self.use_rope_real = t.transformer.encoder.layers[0].self_attention_rope.use_rope_real
        self.controller = MultiplexController(multiplex_count=t.multiplex_count,
                                               eval_multiplex_count=t.multiplex_count)
        # Teacher is frozen before copying. Student tracker components must be unfrozen.
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(not name.startswith(('backbone.', 'decoder.quality_head.')))

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def new_state(self, num_objects, device, object_ids=None, random_slots=False, num_frames=None):
        if num_frames is not None and num_frames < 1:
            raise ValueError('num_frames must be positive when the clip length is known')
        if num_objects < 1:
            raise ValueError('At least one initial box is required')
        mux = self.controller.get_state(num_objects, device=device, dtype=torch.float32,
                                        random=random_slots)
        if object_ids is not None:
            if len(object_ids) != num_objects or len(set(object_ids)) != num_objects:
                raise ValueError('object_ids must be unique and match initial boxes')
            mux.object_ids = list(object_ids)
        return BoxTrackState(mux, num_frames=num_frames)

    @torch.no_grad()
    def encode_images(self, images):
        """Images [T,3,H,W], using the same normalization as the SA-V training preset."""
        self.backbone.eval()
        out = self.backbone.forward_image(NestedTensor(images, None),
                                          need_sam3_out=False, need_interactive_out=False, need_propagation_out=True)
        neck = out['sam2_backbone_out']
        return neck['backbone_fpn'][-1].tensors, neck['vision_pos_enc'][-1]

    def _fuse_memory(self, image, pos, state):
        b = state.mux.num_buckets
        image_seq = image.flatten(2).permute(2, 0, 1)
        pos_seq = pos.flatten(2).permute(2, 0, 1)
        if not state.entries:
            return image.expand(b, -1, -1, -1)
        # Keep initial conditioning frame + six recent spatial memories by default.
        spatial = [state.entries[0]] + state.entries[1:][-(self.num_maskmem-1):]
        memories, positions, images, image_positions = [], [], [], []
        for entry in spatial:
            age = state.frame_idx - entry['frame_idx']
            if entry['frame_idx'] == 0:
                ti = self.num_maskmem-age-1 if 0 < age < self.num_maskmem else self.num_maskmem-1
            else:
                ti = min(age-1, self.num_maskmem-2)
            tp = self.maskmem_tpos_enc[ti]
            memories.append(entry['memory'].flatten(2).permute(2, 0, 1))
            positions.append(entry['pos'].flatten(2).permute(2, 0, 1) + tp)
            images.append(entry['image'].flatten(2).permute(2, 0, 1))
            image_positions.append(entry['image_pos'].flatten(2).permute(2, 0, 1) + tp)
        clip_length = getattr(state, 'num_frames', None)
        pointer_limit = self.max_obj_ptrs if clip_length is None else min(clip_length, self.max_obj_ptrs)
        pointers = [state.entries[0]]
        if pointer_limit > 1:
            pointers += list(reversed(state.entries[1:][-(pointer_limit-1):]))
        ptr = torch.cat([e['ptr'] for e in pointers], 1).transpose(0, 1)
        ages = image.new_tensor([state.frame_idx-e['frame_idx'] for e in pointers])
        tp = self.obj_ptr_tpos_proj(get_1d_sine_pe(ages / max(pointer_limit-1, 1), dim=self.hidden_dim))
        tp = tp.repeat_interleave(self.multiplex_count, 0).unsqueeze(1).expand(-1, b, -1)
        memories.append(ptr)
        positions.append(tp)
        out = self.memory_attention(image=image_seq, src=image_seq.expand(-1, b, -1),
                                    memory_image=torch.cat(images), memory=torch.cat(memories),
                                    image_pos=pos_seq, src_pos=pos_seq.expand(-1, b, -1),
                                    memory_image_pos=torch.cat(image_positions),
                                    memory_pos=torch.cat(positions), num_obj_ptr_tokens=len(ptr))
        return out['memory'].permute(1, 2, 0).reshape(b, self.hidden_dim, *image.shape[-2:])

    @staticmethod
    def _mux_boxes(mux, boxes):
        # Preserve subpixel coordinates through the mux matrix multiply under AMP.
        with torch.autocast(boxes.device.type, enabled=False):
            return mux.mux(boxes.float())

    def _maybe_clip_boxes(self, boxes):
        """Keep normalized xyxy boxes in the image domain when requested."""
        # Some lightweight parity tests construct the module with ``__new__``;
        # preserve their legacy default when the optional attribute is absent.
        return boxes.float().clamp(0., 1.) if getattr(self, 'clip_boxes', False) else boxes

    def step_features(self, image, pos, state, initial_boxes=None, memory_boxes=None,
                      memory_presence=None, return_intermediate=False):
        """One recurrent step. memory_* overrides are training-only warm-up inputs."""
        mux = state.mux
        first = state.frame_idx == 0
        if first != (initial_boxes is not None):
            raise ValueError('Provide initial boxes exactly once, on the first frame')
        if initial_boxes is not None and (initial_boxes.shape != (mux.total_valid_entries, 4)
                                          or not valid_boxes(initial_boxes).all()):
            raise ValueError('Initial boxes must be nonempty normalized xyxy, one per object')
        if (not self.training and not getattr(self, 'allow_eval_memory_overrides', False)
                and (memory_boxes is not None or memory_presence is not None)):
            raise ValueError('Teacher memory overrides are not allowed during inference')
        valid = mux.mux(image.new_ones(mux.total_valid_entries, 1)).squeeze(-1)
        extra = (valid[..., None] * self.output_valid_embed[None]
                 + (1-valid[..., None]) * self.output_invalid_embed[None])
        features = self._fuse_memory(image, pos, state)
        # Initialize object-specific tokens using image+box memory, not an interactive mask decoder.
        if first:
            initial_memory, _ = self.memory_encoder(image, self._mux_boxes(mux, initial_boxes), valid, valid, valid)
            features = features + initial_memory
        pe = self.image_pe_layer(image.shape[-2:]).unsqueeze(0).to(features.dtype)
        decoder_kwargs = {"return_intermediate": True} if return_intermediate else {}
        if self.box_variant == "detector_rect_v3":
            from sam3.model.box_ops import box_xyxy_to_cxcywh
            if first:
                state.reference_boxes = box_xyxy_to_cxcywh(initial_boxes.float()).detach()
            refs = self._mux_boxes(mux, state.reference_boxes)
            # Padded slots use a neutral anchor, never a valid target/reference.
            refs = refs*valid[..., None]+.5*(1-valid[..., None])
            out = self.decoder(features, pe, extra, reference_boxes=refs, **decoder_kwargs)
        else:
            out = self.decoder(features, pe, extra, **decoder_kwargs)
        with torch.autocast(image.device.type, enabled=False):
            boxes = mux.demux(out['boxes'].float())
        boxes = self._maybe_clip_boxes(boxes)
        logits = mux.demux(out['object_score_logits'])
        presence = (logits > self.object_score_logit_threshold).float()
        if first:
            presence = torch.ones_like(presence)
        ptr = self.obj_ptr_proj(out['tokens'])
        slot_probability = mux.mux(presence)
        ptr = slot_probability * ptr + (1-slot_probability) * self.no_obj_ptr_linear(ptr)
        written_boxes = initial_boxes if first else (boxes if memory_boxes is None else memory_boxes)
        written_boxes = self._maybe_clip_boxes(written_boxes)
        written_presence = (torch.ones_like(presence) if first else
                            (presence if memory_presence is None else memory_presence))
        slot_presence = mux.mux(written_presence).squeeze(-1)
        conditioning = valid if first else torch.zeros_like(valid)
        memory, memory_pos = self.memory_encoder(image, self._mux_boxes(mux, written_boxes), slot_presence,
                                                 conditioning, valid)
        # Padded slots contribute the pretrained no-object embedding, as in the mask encoder.
        memory = memory + ((1-slot_presence)[..., None] * self.no_obj_embed_spatial[None]).sum(1)[..., None, None]
        entry = dict(memory=memory, pos=memory_pos, ptr=ptr, image=image, image_pos=pos,
                     frame_idx=state.frame_idx)
        if self.box_variant == "detector_rect_v3":
            # Official box refinement detaches references between refinement steps.
            # Here successive steps are frames: this temporal policy is new.
            from .aligned_modules import next_reference_boxes
            old_reference = (state.reference_boxes if not first and
                             getattr(self, 'hold_reference_on_absence', False) else None)
            state.reference_boxes = next_reference_boxes(
                written_boxes, old_reference, presence,
                clip_boxes=getattr(self, 'clip_boxes', False))
        state.entries.append(entry)
        # Bounded bank; training retains graph connections within the sampled clip.
        keep = max(self.num_maskmem, self.max_obj_ptrs)
        if len(state.entries) > keep:
            state.entries = state.entries[:1] + state.entries[-(keep-1):]
        state.frame_idx += 1
        result = dict(boxes=boxes, object_score_logits=logits, memory=memory, obj_ptr=ptr,
                      is_initial=first, queries=mux.demux(out['tokens'].float()))
        if return_intermediate:
            result['aux_outputs'] = [dict(boxes=self._maybe_clip_boxes(mux.demux(stage['boxes'].float())),
                queries=mux.demux(stage['tokens'].float()),
                object_score_logits=mux.demux(stage['object_score_logits'].float()))
                for stage in out['aux_outputs']]
        return result

    @torch.no_grad()
    def track(self, images, initial_boxes, object_ids=None):
        """Mask-free clip inference. For streaming, reuse new_state/step_features."""
        if self.training:
            raise ValueError('Call eval() before inference')
        features, positions = self.encode_images(images)
        state = self.new_state(len(initial_boxes), images.device, object_ids, num_frames=len(images))
        results = []
        for t in range(len(images)):
            out = self.step_features(features[t:t+1], positions[t:t+1], state,
                                     initial_boxes=initial_boxes if t == 0 else None)
            results.append(dict(boxes=initial_boxes if t == 0 else out['boxes'],
                                scores=torch.ones(len(initial_boxes), device=images.device) if t == 0
                                else out['object_score_logits'].sigmoid().squeeze(-1),
                                object_ids=object_ids if object_ids is not None else list(range(len(initial_boxes)))))
        return results
