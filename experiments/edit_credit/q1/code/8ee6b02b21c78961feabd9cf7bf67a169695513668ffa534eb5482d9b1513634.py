import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sum_kernel(
    x_ptr,
    out_ptr,
    total_rows,
    seq_len,
    block_size: tl.constexpr,
):
    # Fixed grid of 256 programs; each loops over rows via tl.num_programs(0).
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    offs = tl.arange(0, block_size)
    mask = offs < seq_len

    for row in range(pid, total_rows, nprog):
        row_start = row * seq_len

        x = tl.load(x_ptr + row_start + offs, mask=mask, other=float("-inf"))

        # Stable softmax: subtract max.
        x_max = tl.max(x, axis=0)
        exp = tl.exp(x - x_max)
        denom = tl.sum(exp, axis=0)
        softmax = exp / denom

        # Sum of the softmax row (numerically == 1.0, computed faithfully).
        # Mask out-of-range lanes so masked lanes contribute 0 to the sum.
        total = tl.sum(tl.where(mask, softmax, 0.0), axis=0)

        tl.store(out_ptr + row, total)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        batch = shape[0]
        seq_len = shape[1]
        rest = 1
        for s in shape[2:]:
            rest *= s
        total_rows = batch * rest
        out = torch.empty(batch, rest, dtype=x.dtype, device=x.device)

        block_size = triton.next_power_of_2(seq_len)
        grid = (256,)
        _softmax_sum_kernel[grid](
            x,
            out,
            total_rows,
            seq_len,
            block_size=block_size,
            num_warps=4,
        )
        return out.reshape(shape[0], -1)
