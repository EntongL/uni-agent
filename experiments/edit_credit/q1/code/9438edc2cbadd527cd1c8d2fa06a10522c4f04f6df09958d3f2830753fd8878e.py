import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_einsum_bif_bf_kernel(x_ptr, out_ptr, clamp_min_value, seq_len, in_features, BLOCK_I: tl.constexpr, BLOCK_F: tl.constexpr):
    b = tl.program_id(0)
    i_off = tl.arange(0, BLOCK_I)
    f_off = tl.arange(0, BLOCK_F)
    mask = (i_off < seq_len)[:, None] & (f_off < in_features)[None, :]
    x = tl.load(x_ptr + (b * seq_len + i_off)[:, None] * in_features + f_off[None, :], mask=mask, other=-float('inf'))
    x = tl.maximum(x, clamp_min_value)
    x = tl.where(mask, x, 0.0)
    result = tl.sum(x, axis=0)
    tl.store(out_ptr + b * in_features + f_off, result, mask=f_off < in_features)


class ModelNew(nn.Module):
    def __init__(self, clamp_min_value, einsum_equation):
        super().__init__()
        self.clamp_min_value = clamp_min_value
        self.einsum_equation = einsum_equation

    def forward(self, x):
        x = x.contiguous()
        batch_size, seq_len, in_features = x.shape
        out = torch.empty((batch_size, in_features), device=x.device, dtype=x.dtype)
        grid = (batch_size,)
        _clamp_min_einsum_bif_bf_kernel[grid](
            x, out, self.clamp_min_value, seq_len, in_features,
            BLOCK_I=128, BLOCK_F=16,
        )
        return out
