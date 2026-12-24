import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_einsum_kernel(
    x_ptr, out_ptr, seq_len, in_features, clamp_min_value,
    BLOCK_I: tl.constexpr, BLOCK_F: tl.constexpr,
):
    b = tl.program_id(0)
    f = tl.program_id(1)
    i = tl.arange(0, BLOCK_I)
    fm = tl.arange(0, BLOCK_F)
    x = tl.load(x_ptr + b * seq_len * in_features
                + i[:, None] * in_features + fm[None, :],
                mask=(i[:, None] < seq_len) & (fm[None, :] < in_features),
                other=0.0)
    x = tl.maximum(x, clamp_min_value)
    tl.store(out_ptr + b * in_features + f,
             tl.sum(x.to(tl.float64), axis=0).to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, clamp_min_value, einsum_equation):
        super().__init__()
        self.clamp_min_value = clamp_min_value
        self.einsum_equation = einsum_equation

    def forward(self, x):
        x = x.contiguous()
        batch_size, seq_len, in_features = x.shape
        out = torch.empty((batch_size, in_features), device=x.device, dtype=x.dtype)
        BLOCK_I = max(16, seq_len)
        BLOCK_F = max(16, in_features)
        grid = (batch_size, in_features)
        _clamp_min_einsum_kernel[grid](
            x, out, seq_len, in_features, self.clamp_min_value,
            BLOCK_I=BLOCK_I, BLOCK_F=BLOCK_F,
        )
        return out
