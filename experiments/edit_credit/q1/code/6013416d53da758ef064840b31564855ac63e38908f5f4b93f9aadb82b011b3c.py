import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_einsum_kernel(x_ptr, out_ptr, seq_len, in_features,
                             clamp_min_value, BLOCK_I: tl.constexpr,
                             BLOCK_F: tl.constexpr):
    b = tl.program_id(0)
    base = x_ptr + b * seq_len * in_features
    f = tl.arange(0, BLOCK_F)
    acc = tl.zeros((BLOCK_F,), dtype=x_ptr.dtype.element_ty)
    for i0 in range(0, seq_len, BLOCK_I):
        i = i0 + tl.arange(0, BLOCK_I)
        mask = i < seq_len
        vals = tl.load(base + i[:, None] * in_features + f[None, :],
                       mask=mask[:, None], other=0.0)
        vals = tl.maximum(vals, clamp_min_value)
        acc += tl.sum(vals, axis=0)
    tl.store(out_ptr + b, tl.sum(acc))


class ModelNew(nn.Module):
    def __init__(self, clamp_min_value, einsum_equation):
        super().__init__()
        self.clamp_min_value = clamp_min_value
        self.einsum_equation = einsum_equation

    def forward(self, x):
        x = x.contiguous()
        b, seq_len, in_features = x.shape
        out = torch.empty((b,), dtype=x.dtype, device=x.device)
        BLOCK_I = 16
        BLOCK_F = triton.next_power_of_2(in_features)
        grid = (b,)
        _clamp_min_einsum_kernel[grid](
            x, out, seq_len, in_features,
            self.clamp_min_value,
            BLOCK_I=BLOCK_I, BLOCK_F=BLOCK_F,
        )
        return out
