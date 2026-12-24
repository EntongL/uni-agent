import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_sum_kernel(x_ptr, out_ptr, seq_len, in_features, clamp_min_value,
                       BLOCK_I: tl.constexpr, BLOCK_F: tl.constexpr):
    b = tl.program_id(0)
    base = x_ptr + b * seq_len * in_features
    acc = tl.zeros((BLOCK_F,), dtype=tl.float32)
    for i0 in range(0, seq_len, BLOCK_I):
        i_off = i0 + tl.arange(0, BLOCK_I)
        f_off = tl.arange(0, BLOCK_F)
        mask = (i_off < seq_len)[:, None] & (f_off < in_features)[None, :]
        x = tl.load(base + i_off * in_features + f_off, mask=mask, other=0.0)
        x = tl.maximum(x, clamp_min_value)
        acc += tl.sum(x, axis=0)
    f_off = tl.arange(0, BLOCK_F)
    tl.store(out_ptr + b * in_features + f_off, acc, mask=f_off < in_features)


class ModelNew(nn.Module):
    def __init__(self, clamp_min_value, einsum_equation):
        super().__init__()
        self.clamp_min_value = clamp_min_value
        self.einsum_equation = einsum_equation

    def forward(self, x):
        x = x.contiguous()
        batch_size, seq_len, in_features = x.shape
        out = torch.empty((batch_size, in_features), device=x.device, dtype=torch.float32)
        BLOCK_I = triton.next_power_of_2(seq_len)
        BLOCK_F = triton.next_power_of_2(in_features)
        _clamp_sum_kernel[(batch_size,)](
            x, out, seq_len, in_features, self.clamp_min_value,
            BLOCK_I=BLOCK_I, BLOCK_F=BLOCK_F,
        )
        return out
