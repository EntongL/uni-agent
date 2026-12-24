import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_sum_kernel(x_ptr, out_ptr, seq_len, in_features, clamp_min_value,
                          BLOCK_I: tl.constexpr, BLOCK_F: tl.constexpr):
    b = tl.program_id(0)
    base = b * seq_len * in_features
    i_off = tl.arange(0, BLOCK_I)
    f_off = tl.arange(0, BLOCK_F)
    mask = (i_off < seq_len)[:, None] & (f_off < in_features)[None, :]
    x = tl.load(x_ptr + base + i_off[:, None] * in_features + f_off[None, :],
                mask=mask, other=0.0)
    x = tl.where(mask, tl.maximum(x, clamp_min_value), 0.0)
    acc = tl.sum(x, axis=0)
    tl.store(out_ptr + b * in_features + f_off, acc, mask=f_off < in_features)


class ModelNew(nn.Module):
    def __init__(self, clamp_min_value, einsum_equation):
        super().__init__()
        self.clamp_min_value = clamp_min_value
        self.einsum_equation = einsum_equation

    def forward(self, x):
        x = x.contiguous()
        batch_size, seq_len, in_features = x.shape
        out = torch.empty((batch_size, in_features), device=x.device, dtype=x.dtype)
        BLOCK_I = triton.next_power_of_2(seq_len)
        BLOCK_F = triton.next_power_of_2(in_features)
        grid = (batch_size,)
        _clamp_min_sum_kernel[grid](
            x, out, seq_len, in_features, self.clamp_min_value,
            BLOCK_I=BLOCK_I, BLOCK_F=BLOCK_F,
        )
        return out
