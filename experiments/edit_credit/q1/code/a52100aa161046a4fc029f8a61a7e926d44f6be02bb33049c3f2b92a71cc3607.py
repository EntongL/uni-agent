import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_cumsum_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # Parallelize over rows. Each program handles one row r and computes the
    # inclusive prefix sum along dim 0 by cumsumming the rounded block of rows
    # [0 .. r]. Fixed grid of 256 programs; tiles looped with tl.num_programs(0).
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    r = pid
    while r < M:
        offs = tl.arange(0, BLOCK_N)
        nmask = offs < N
        moffs = tl.arange(0, BLOCK_M)
        mmask = moffs <= r
        tile = tl.load(X + moffs[:, None] * N + offs[None, :],
                       mask=mmask[:, None] & nmask[None, :], other=0.0)
        tile = tl.where(tile >= 0, tl.floor(tile + 0.5), tl.ceil(tile - 0.5))
        acc = tl.cumsum(tile, axis=0)
        val = tl.sum(tl.where((moffs == r)[:, None], acc, 0.0), axis=0)
        tl.store(Out + r * N + offs, val, mask=nmask)
        r += nprog


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_N = max(1, triton.next_power_of_2(N))
        BLOCK_M = 64
        _round_cumsum_kernel[(256,)](
            x, out, M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        return out
