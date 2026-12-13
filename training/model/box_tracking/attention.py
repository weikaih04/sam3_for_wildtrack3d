"""Trainable SDPA backend selection without altering the official inference code."""
import math
import torch
from torch.nn import functional as F
from sam3.model.decoder import SimpleRoPEAttention, apply_rotary_enc, apply_rotary_enc_real


class TrainingRoPEAttention(SimpleRoPEAttention):
    def __init__(self, source):
        side = math.isqrt(source.freqs_cis.shape[0])
        super().__init__(d_model=source.freqs_cis.shape[-1]*2*source.num_heads,
                         num_heads=source.num_heads, dropout_p=source.dropout_p,
                         rope_k_repeat=source.rope_k_repeat, feat_sizes=(side, side),
                         use_rope_real=source.use_rope_real)
        self.compute_cis = source.compute_cis
        self.freqs_cis = source.freqs_cis.clone()

    def forward(self, q, k, v, num_k_exclude_rope=0):
        b, n, c = q.shape
        side = math.isqrt(n)
        if side*side != n:
            raise ValueError('Spatial RoPE expects a square feature grid')
        freqs = self.freqs_cis.to(q.device)
        if len(freqs) != n:
            freqs = self.compute_cis(end_x=side, end_y=side, device=q.device)
        self.freqs_cis = freqs
        q = q.reshape(b, n, self.num_heads, -1).transpose(1, 2)
        k = k.reshape(b, k.shape[1], self.num_heads, -1).transpose(1, 2)
        # Decoupled attention broadcasts image keys over multiplex buckets.
        v = v.reshape(v.shape[0], v.shape[1], self.num_heads, -1).transpose(1, 2)
        spatial_count = k.shape[-2]-num_k_exclude_rope
        if self.use_rope_real:
            q, rotated = apply_rotary_enc_real(q, k[..., :spatial_count, :],
                freqs_cis_real=freqs.real, freqs_cis_imag=freqs.imag,
                repeat_freqs_k=self.rope_k_repeat)
        else:
            q, rotated = apply_rotary_enc(q, k[..., :spatial_count, :], freqs,
                                          repeat_freqs_k=self.rope_k_repeat)
        # Do not overwrite views participating in autograd.
        k = torch.cat((rotated, k[..., spatial_count:, :]), -2)
        out = F.scaled_dot_product_attention(q, k, v,
                    dropout_p=self.dropout_p if self.training else 0.)
        return out.transpose(1, 2).reshape(b, n, v.shape[-1]*self.num_heads)


def enable_training_attention(encoder):
    for module in encoder.modules():
        for name, child in list(module.named_children()):
            if isinstance(child, SimpleRoPEAttention) and not isinstance(child, TrainingRoPEAttention):
                setattr(module, name, TrainingRoPEAttention(child))
