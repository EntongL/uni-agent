import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(
    x_ptr, out_ptr,
    seq_len, in_features,
    clamp_min_value,
    BLOCK_I: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    b = tl.program_id(0)
    i = tl.arange(0, BLOCK_I)
    f = tl.arange(0, BLOCK_F)

    mask = (i < seq_len)[:, None] & (f < in_features)[None, :]
    x = tl.load(
        x_ptr + b * seq_len * in_features
        + i[:, None] * in_features
        + f[None, :],
        mask=mask,
        other=0.0,
    )
    x = tl.maximum(x, clamp_min_value)
    # DIAGNOSTIC: sum only the first row (i == 0), not the full reduction.
    s = tl.sum(tl.where(i[:, None] == 0, x, 0.0), axis=0)
    tl.store(out_ptr + b * in_features + f, s, mask=(f < in_features))


class ModelNew(nn.Module):
    def __init__(self, clamp_min_value, einsum_equation):
        super().__init__()
        self.clamp_min_value = clamp_min_value
        self.einsum_equation = einsum_equation

    def forward(self, x):
        x = x.contiguous()
        b, seq_len, in_features = x.shape
        out = torch.empty((b, in_features), device=x.device, dtype=x.dtype)
        BLOCK_I = max(1, triton.next_power_of_2(seq_len))
        BLOCK_F = max(1, triton.next_power_of_2(in_features))
        grid = (b,)
        _diag_kernel[grid](
            x, out,
            seq_len, in_features,
            self.clamp_min_value,
            BLOCK_I=BLOCK_I,
            BLOCK_F=BLOCK_F,
            num_warps=1,
        )
        return out
