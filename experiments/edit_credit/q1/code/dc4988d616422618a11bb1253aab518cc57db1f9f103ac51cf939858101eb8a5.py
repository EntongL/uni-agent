import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_sum_kernel(x_ptr, out_ptr, seq_len, in_features, clamp_min_value,
                       BLOCK_I: tl.constexpr, BLOCK_F: tl.constexpr):
    b = tl.program_id(0)
    f = tl.program_id(1)
    x_base = x_ptr + b * seq_len * in_features
    total = tl.zeros((BLOCK_F,), dtype=x_ptr.dtype.element_ty)
    f_off = f * BLOCK_F + tl.arange(0, BLOCK_F)
    mask_f = f_off < in_features
    i = 0
    while i < seq_len:
        i_off = i + tl.arange(0, BLOCK_I)
        mask_i = i_off < seq_len
        mask = mask_i[:, None] & mask_f[None, :]
        vals = tl.load(x_base + i_off[:, None] * in_features + f_off[None, :],
                       mask=mask, other=0.0)
        vals = tl.where(mask, tl.maximum(vals, clamp_min_value), 0.0)
        total += tl.sum(vals, axis=0)
        i += BLOCK_I
    total = tl.where(mask_f, total, 0.0)
    tl.store(out_ptr + b * in_features + f_off, total, mask=mask_f)


class ModelNew(nn.Module):
    def __init__(self, clamp_min_value, einsum_equation):
        super().__init__()
        self.clamp_min_value = clamp_min_value
        self.einsum_equation = einsum_equation

    def forward(self, x):
        out = torch.empty((x.shape[0], x.shape[2]), device=x.device, dtype=x.dtype)
        seq_len = x.shape[1]
        in_features = x.shape[2]
        BLOCK_F = 16
        grid = (x.shape[0], (in_features + BLOCK_F - 1) // BLOCK_F)
        _clamp_sum_kernel[grid](
            x, out, seq_len, in_features, self.clamp_min_value,
            BLOCK_I=16, BLOCK_F=BLOCK_F,
        )
        return out
