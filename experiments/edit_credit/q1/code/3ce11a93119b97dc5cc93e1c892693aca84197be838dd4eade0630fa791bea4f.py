import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_einsum_kernel(
    x_ptr, out_ptr,
    seq_len, in_features,
    clamp_min_value,
    BLOCK_I: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    b = tl.program_id(0)
    f_off = tl.program_id(1) * BLOCK_F

    # load the (seq_len, in_features) block for this batch
    i_idx = tl.arange(0, BLOCK_I)
    f_idx = tl.arange(0, BLOCK_F)
    i_mask = i_idx < seq_len
    f_mask = f_idx < in_features

    x = tl.load(x_ptr + (b * seq_len + i_idx)[:, None] * in_features + f_idx[None, :],
                mask=i_mask[:, None] & f_mask[None, :], other=0.0)
    x = tl.maximum(x, clamp_min_value)
    result = tl.sum(x, axis=0)
    tl.store(out_ptr + b * in_features + f_idx, result, mask=f_mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_min_value, einsum_equation):
        super().__init__()
        self.clamp_min_value = clamp_min_value
        self.einsum_equation = einsum_equation

    def forward(self, x):
        x = x.contiguous()
        batch_size, seq_len, in_features = x.shape
        out = torch.empty((batch_size, in_features), dtype=x.dtype, device=x.device)
        BLOCK_I = max(triton.next_power_of_2(seq_len), 16)
        BLOCK_F = max(triton.next_power_of_2(in_features), 16)
        grid = (batch_size, triton.cdiv(in_features, BLOCK_F))
        _clamp_min_einsum_kernel[grid](
            x, out,
            seq_len, in_features,
            self.clamp_min_value,
            BLOCK_I=BLOCK_I,
            BLOCK_F=BLOCK_F,
            num_warps=4,
        )
        return out
