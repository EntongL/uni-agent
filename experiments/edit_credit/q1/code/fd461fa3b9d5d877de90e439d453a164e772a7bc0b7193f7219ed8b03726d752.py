import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avg_pool1d_nan_to_num_kernel(
    x_ptr, out_ptr,
    batch, channels, seq_len,
    BLOCK_SEQ: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // channels
    c = pid % channels

    base = (b * channels + c) * seq_len
    offs = tl.arange(0, BLOCK_SEQ)
    mask = offs < seq_len
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    total = tl.sum(x, axis=0)
    result = total / seq_len
    # nan_to_num: replace NaN and Inf with 0.
    # NaN is the only value not equal to itself; Inf fails the finite bound.
    is_nan = result != result
    is_finite = (result > -1e30) & (result < 1e30)
    result = tl.where(is_nan | (~is_finite), 0.0, result)
    tl.store(out_ptr + b * channels + c, result)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, channels, seq_len = x.shape
        out = torch.empty((batch, channels, 1), dtype=x.dtype, device=x.device)
        BLOCK_SEQ = triton.next_power_of_2(seq_len)
        grid = (batch * channels,)
        _adaptive_avg_pool1d_nan_to_num_kernel[grid](
            x, out, batch, channels, seq_len,
            BLOCK_SEQ=BLOCK_SEQ,
        )
        return out
