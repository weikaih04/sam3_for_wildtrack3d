from copy import deepcopy

import torch
from torch import nn
from sam3.model.multiplex_mask_decoder import MLP


class MultiplexBoxDecoder(nn.Module):
    """Keep the pretrained two-way transformer and tokens; omit all mask outputs."""

    def __init__(self, mask_decoder):
        super().__init__()
        d = mask_decoder
        if d.decode_mask_attribute_with_shared_tokens or d.decode_mask_with_shared_tokens:
            raise ValueError('This adapter requires the released separate-attribute token layout')
        if not d.pred_obj_scores:
            raise ValueError('Object presence prediction is required')
        self.multiplex_count = d.multiplex_count
        self.tokens_per_object = d.num_mask_output_per_object
        self.transformer = deepcopy(d.transformer)
        self.obj_score_token = deepcopy(d.obj_score_token)
        self.iou_token = deepcopy(d.iou_token)  # retained for pretrained transformer context
        self.object_tokens = deepcopy(d.mask_tokens)
        self.presence_head = deepcopy(d.pred_obj_score_head)
        self.quality_head = deepcopy(d.iou_prediction_head).requires_grad_(False)
        self.box_head = MLP(d.transformer_dim, d.transformer_dim, 4, 3)
        # Keep the released quality-head selection as the default, while making
        # hypothesis choice explicit for offline diagnostics.  This is useful
        # because the box branch reuses mask hypotheses but the frozen mask IoU
        # head has never been trained to rank box quality.
        self.hypothesis_mode = "quality"

    def forward(self, features, image_pe, slot_embeddings, reference_boxes=None, return_intermediate=False):
        b = features.shape[0]
        m = self.multiplex_count
        objects = self.object_tokens.weight.reshape(1, m, self.tokens_per_object, -1)
        objects = objects + slot_embeddings.unsqueeze(2)
        attributes = torch.cat((self.obj_score_token.weight, self.iou_token.weight), 0)
        tokens = torch.cat((attributes.unsqueeze(0).expand(b, -1, -1), objects.flatten(1, 2)), 1)
        stages = []
        if return_intermediate:
            hs, _, stages = self.transformer(features, image_pe.expand(b, -1, -1, -1),
                                              tokens, return_intermediate=True)
        else:
            hs, _ = self.transformer(features, image_pe.expand(b, -1, -1, -1), tokens)
        # Released propagation path selects the best predicted-IoU hypothesis token.
        candidates = hs[:, 2*m:].reshape(b, m, self.tokens_per_object, -1)
        quality_scores = self.quality_head(hs[:, m:2*m]).reshape(b, m, self.tokens_per_object)
        if self.hypothesis_mode == "quality":
            best = quality_scores.argmax(-1)
            object_tokens = candidates.gather(2, best[..., None, None].expand(
                b, m, 1, candidates.shape[-1])).squeeze(2)
        elif self.hypothesis_mode == "mean":
            best = quality_scores.argmax(-1)
            object_tokens = candidates.mean(2)
        else:
            try:
                index = int(self.hypothesis_mode)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Unknown hypothesis mode: {self.hypothesis_mode}") from exc
            if not 0 <= index < self.tokens_per_object:
                raise ValueError(f"Hypothesis index out of range: {index}")
            best = torch.full((b, m), index, device=hs.device, dtype=torch.long)
            object_tokens = candidates[:, :, index]
        boxes = self._predict_boxes(object_tokens, reference_boxes)
        result = dict(boxes=boxes, tokens=object_tokens,
                    quality_scores=quality_scores, selected_hypothesis=best,
                    object_score_logits=self.presence_head(hs[:, :m]))
        if return_intermediate:
            result['aux_outputs'] = []
            for stage in stages[:-1]:
                candidates = stage[:, 2*m:].reshape(b, m, self.tokens_per_object, -1)
                selected = (candidates.mean(2) if self.hypothesis_mode == 'mean' else
                            candidates.gather(2, best[..., None, None].expand(
                                b, m, 1, candidates.shape[-1])).squeeze(2))
                result['aux_outputs'].append(dict(tokens=selected,
                    boxes=self._predict_boxes(selected, reference_boxes),
                    object_score_logits=self.presence_head(stage[:, :m])))
        return result


    def _predict_boxes(self, object_tokens, reference_boxes=None):
        raw = self.box_head(object_tokens).float().sigmoid()
        # Ordered, bounded xyxy without sorting or clipping gradients at image boundaries.
        lo = raw[..., :2]
        hi = lo + (1 - lo) * raw[..., 2:]
        return torch.cat((lo, hi), -1)


class BoxMemoryEncoder(nn.Module):
    """Feature-grid box geometry + copied image projection/fuser/output projection.

    No mask downsampler, mask logits, high-resolution rasterization or segmentation
    head. Six analytic channels per slot are computed directly at feature resolution.
    """

    def __init__(self, mask_encoder, multiplex_count, dim):
        super().__init__()
        self.multiplex_count = multiplex_count
        self.geometry_proj = nn.Sequential(nn.Conv2d(6*multiplex_count, dim, 1),
                                           nn.GELU(), nn.Conv2d(dim, dim, 1))
        self.pix_feat_proj = deepcopy(mask_encoder.pix_feat_proj)
        self.fuser = deepcopy(mask_encoder.fuser)
        self.out_proj = deepcopy(mask_encoder.out_proj)
        self.position_encoding = deepcopy(mask_encoder.position_encoding)

    def forward(self, image_features, boxes, presence, conditioning, slot_valid):
        boxes = boxes.float()
        b, m, _ = boxes.shape
        h, w = image_features.shape[-2:]
        x = (torch.arange(w, device=boxes.device, dtype=boxes.dtype) + .5) / w
        y = (torch.arange(h, device=boxes.device, dtype=boxes.dtype) + .5) / h
        x, y = torch.meshgrid(x, y, indexing='xy')
        x0, y0, x1, y1 = boxes.unbind(-1)
        distances = torch.stack((x-x0[..., None, None], x1[..., None, None]-x,
                                 y-y0[..., None, None], y1[..., None, None]-y), 2)
        sides = (distances * 40).sigmoid()
        occupancy = sides[:, :, 0:1] * sides[:, :, 1:2] * sides[:, :, 2:3] * sides[:, :, 3:4]
        gate = (presence * slot_valid)[..., None, None, None]
        geometry = torch.cat((distances * gate, occupancy * gate,
                              conditioning[..., None, None, None].expand(b, m, 1, h, w)), 2)
        geometry = geometry * slot_valid[..., None, None, None]
        fused = self.pix_feat_proj(image_features) + self.geometry_proj(geometry.flatten(1, 2))
        memory = self.out_proj(self.fuser(fused))
        return memory, self.position_encoding(memory).to(memory.dtype)
