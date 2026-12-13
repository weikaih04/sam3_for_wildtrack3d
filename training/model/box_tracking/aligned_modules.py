"""Detector box decoding and inherited mask downsampling for rectangle memory.

The tracking decoder still supplies tracking tokens. This is component-level
alignment, not replacement with the complete detector query decoder.
"""
from copy import deepcopy
import torch
from torch import nn
from sam3.model.model_misc import MLP, inverse_sigmoid
from sam3.model.box_ops import box_cxcywh_to_xyxy, box_xyxy_to_cxcywh
from .modules import MultiplexBoxDecoder


def predict_reference_boxes(box_head, box_norm, tokens, reference_boxes):
    """Shared V2 detector-head equation; coordinates stay FP32 under AMP."""
    if reference_boxes is None or reference_boxes.shape != (*tokens.shape[:-1], 4):
        raise ValueError('Detector decoding needs one normalized cxcywh reference per slot')
    delta = box_head(box_norm(tokens))
    coords = (inverse_sigmoid(reference_boxes.float()) + delta.float()).sigmoid()
    return box_cxcywh_to_xyxy(coords)


def next_reference_boxes(boxes, previous_reference, presence, *, clip_boxes):
    """V2 temporal policy: detach anchors and retain them through absences."""
    boxes = boxes.float().clamp(0., 1.) if clip_boxes else boxes.float()
    if previous_reference is not None:
        boxes = torch.where(presence.bool().reshape(-1, 1), boxes,
                            box_cxcywh_to_xyxy(previous_reference.float()))
    return box_xyxy_to_cxcywh(boxes).detach()


class DetectorReferenceBoxDecoder(MultiplexBoxDecoder):
    def __init__(self, mask_decoder):
        super().__init__(mask_decoder)
        dim = mask_decoder.transformer_dim
        self.box_head = MLP(dim, dim, 4, 3)
        self.box_norm = nn.LayerNorm(dim)

    def load_detector(self, checkpoint):
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        state = state.get('model', state)
        for module, prefix in ((self.box_head, 'detector.transformer.decoder.bbox_embed.'),
                               (self.box_norm, 'detector.transformer.decoder.norm.')):
            weights = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
            if not weights:
                raise ValueError(f'Missing official detector weights: {prefix}')
            module.load_state_dict(weights, strict=True)

    def _predict_boxes(self, tokens, reference_boxes=None):
        # Matches sam3_image._forward_heads: bbox_embed(normalized decoder output)
        # + inverse_sigmoid(reference), sigmoid, cxcywh -> xyxy. Do not xyxy-clamp.
        return predict_reference_boxes(self.box_head, self.box_norm, tokens, reference_boxes)


class RectangleMemoryEncoder(nn.Module):
    def __init__(self, teacher):
        super().__init__()
        if not teacher.apply_sigmoid_to_mask_logits_for_mem_enc or not teacher.condition_as_mask_input:
            raise ValueError('Rectangle memory requires the released probability/conditioning contract')
        if teacher.non_overlap_masks_for_mem_enc:
            raise ValueError('Non-overlap constraints need a separate rectangle-memory implementation')
        source = teacher.maskmem_backbone
        self.image_size = teacher.image_size
        self.multiplex_count = teacher.multiplex_count
        # Preserve all official convolution/LayerNorm/GELU and interpolation layers.
        self.box_downsampler = deepcopy(source.mask_downsampler)
        self.pix_feat_proj = deepcopy(source.pix_feat_proj)
        self.fuser = deepcopy(source.fuser)
        self.out_proj = deepcopy(source.out_proj)
        self.position_encoding = deepcopy(source.position_encoding)
        for name, value in [('probability_scale', teacher.sigmoid_scale_for_mem_enc),
                            ('probability_bias', teacher.sigmoid_bias_for_mem_enc),
                            ('condition_fg', teacher.condition_as_mask_input_fg),
                            ('condition_bg', teacher.condition_as_mask_input_bg)]:
            self.register_buffer(name, torch.tensor(float(value)))

    def rasterize(self, boxes, presence, conditioning, slot_valid):
        # Smooth rectangle edges, one input-pixel transition scale. Geometry is
        # FP32 under AMP; no learned geometry projection or segmentation head.
        boxes = boxes.float()
        n = self.image_size
        x = (torch.arange(n, device=boxes.device, dtype=torch.float32)+.5)/n
        x0,y0,x1,y1 = boxes.unbind(-1)
        horizontal = ((x-x0[...,None])*n).sigmoid()*((x1[...,None]-x)*n).sigmoid()
        vertical = ((x-y0[...,None])*n).sigmoid()*((y1[...,None]-x)*n).sigmoid()
        probability = vertical[..., :, None]*horizontal[..., None, :]
        probability = probability*presence.float()[...,None,None]
        foreground = (probability*self.probability_scale+self.probability_bias)*slot_valid[...,None,None]
        cond = (conditioning.float()*self.condition_fg+(1-conditioning.float())*self.condition_bg)
        cond = (cond*slot_valid)[...,None,None].expand_as(foreground)
        # Official layout: all M foreground channels, then all M condition channels.
        return torch.cat((foreground,cond),dim=1)

    def forward(self, image_features, boxes, presence, conditioning, slot_valid):
        packed = self.rasterize(boxes,presence,conditioning,slot_valid)
        geometry = self.box_downsampler(packed)
        memory = self.out_proj(self.fuser(self.pix_feat_proj(image_features)+geometry))
        return memory, self.position_encoding(memory).to(memory.dtype)
