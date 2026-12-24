import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_cumsum_kernel(x_ptr, out_ptr, M, N,
                         BLOCK_N: tl.constexpr):
    # Each program handles one column (BLOCK_N == 1) and walks down all rows,
    # keeping a scalar running sum to build the inclusive prefix along dim 0.
    n = tl.program_id(0)
    if n >= N:
        return
    acc = 0.0
    for m in range(M):
        val = tl.load(x_ptr + m * N + n)
        base = tl.floor(val + 0.5)
        frac = val - tl.floor(val)
        is_half = (frac == 0.5) & (base % 2 != 0)
        val = tl.where(is_half, base - 1, base)
        acc += val
        tl.store(out_ptr + m * N + n, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        _round_cumsum_kernel[(N,)](
            x, out, M, N,
            BLOCK_N=1,
        )
        return out
