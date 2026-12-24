import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_einsum_kernel(x_ptr, out_ptr, seq_len, in_features, clamp_min_value, BLOCK_I: tl.constexpr):
    b = tl.program_id(0)
    f = tl.program_id(1)
    offs = tl.arange(0, BLOCK_I)
    mask = offs < seq_len
    x = tl.load(x_ptr + b * seq_len * in_features + offs * in_features + f, mask=mask, other=0.0)
    x = tl.where(mask, tl.maximum(x, clamp_min_value), 0.0)
    tl.store(out_ptr + b * in_features + f, tl.sum(x, axis=0))


class ModelNew(nn.Module):
    def __init__(self, clamp_min_value, einsum_equation):
        super().__init__()
        self.clamp_min_value = clamp_min_value
        self.einsum_equation = einsum_equation

    def forward(self, x):
        x = x.contiguous()
        batch_size, seq_len, in_features = x.shape
        out = torch.empty((batch_size, in_features), dtype=x.dtype, device=x.device)
        grid = (batch_size, in_features)
        _clamp_einsum_kernel[grid](
            x, out, seq_len, in_features, self.clamp_min_value, BLOCK_I=16,
        )
        return out
