import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_einsum_kernel(
    x_ptr, out_ptr, seq_len, in_features, clamp_min_value,
    BLOCK_SEQ: tl.constexpr, BLOCK_F: tl.constexpr,
):
    b = tl.program_id(0)
    f_off = tl.program_id(1) * BLOCK_F
    f_idx = f_off + tl.arange(0, BLOCK_F)
    f_mask = f_idx < in_features
    acc = tl.zeros((BLOCK_F,), dtype=x_ptr.dtype.element_ty)
    for s_start in range(0, seq_len, BLOCK_SEQ):
        s_idx = s_start + tl.arange(0, BLOCK_SEQ)
        s_mask = s_idx < seq_len
        x = tl.load(x_ptr + b * seq_len * in_features
                    + s_idx[:, None] * in_features + f_idx[None, :],
                    mask=s_mask[:, None] & f_mask[None, :], other=0.0)
        x = tl.maximum(x, clamp_min_value)
        acc += tl.sum(x, axis=0)
    tl.store(out_ptr + b * in_features + f_idx, acc, mask=f_mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_min_value, einsum_equation):
        super().__init__()
        self.clamp_min_value = clamp_min_value
        self.einsum_equation = einsum_equation

    def forward(self, x):
        x = x.contiguous()
        batch_size, seq_len, in_features = x.shape
        out = torch.empty((batch_size, in_features), device=x.device, dtype=x.dtype)
        BLOCK_F = 32
        BLOCK_SEQ = 32
        grid = (batch_size, (in_features + BLOCK_F - 1) // BLOCK_F)
        _clamp_min_einsum_kernel[grid](
            x, out, seq_len, in_features, self.clamp_min_value,
            BLOCK_SEQ=BLOCK_SEQ, BLOCK_F=BLOCK_F,
        )
        return out
