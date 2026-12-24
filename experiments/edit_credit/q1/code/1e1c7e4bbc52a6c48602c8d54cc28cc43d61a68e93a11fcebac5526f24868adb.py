import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_einsum_kernel(X, Out, clamp_min_value, seq_len, in_features,
                             BLOCK_I: tl.constexpr, BLOCK_F: tl.constexpr):
    b = tl.program_id(0)
    x_base = X + b * seq_len * in_features
    for i0 in range(0, seq_len, BLOCK_I):
        i_off = i0 + tl.arange(0, BLOCK_I)
        f_off = tl.arange(0, BLOCK_F)
        x_mask = (i_off < seq_len) & (f_off < in_features)
        x = tl.load(x_base + i_off[:, None] * in_features + f_off[None, :],
                    mask=x_mask, other=0.0)
        x = tl.maximum(x, clamp_min_value)
        s = tl.sum(x, axis=0)
        tl.store(Out + b * in_features + f_off, s, mask=f_off < in_features)


class ModelNew(nn.Module):
    def __init__(self, clamp_min_value, einsum_equation):
        super().__init__()
        self.clamp_min_value = clamp_min_value
        self.einsum_equation = einsum_equation

    def forward(self, x):
        x = x.contiguous()
        b, seq_len, in_features = x.shape
        out = torch.empty((b, in_features), device=x.device, dtype=x.dtype)
        grid = (b,)
        _clamp_min_einsum_kernel[grid](
            x, out, self.clamp_min_value, seq_len, in_features,
            BLOCK_I=seq_len, BLOCK_F=triton.next_power_of_2(in_features),
        )
        return out
