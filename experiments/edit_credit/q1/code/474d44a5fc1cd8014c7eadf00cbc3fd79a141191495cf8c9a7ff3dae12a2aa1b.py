import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_log_kernel(X, S, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = 0.0
    maxlog = float("-inf")
    start = pid * BLOCK_SIZE
    for off in range(start, N, nprog * BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < N
        x = tl.load(X + idx, mask=mask, other=1.0)
        x = tl.where(mask, x, 1.0)
        lx = tl.log(x)
        total += tl.sum(lx)
        m = tl.max(lx)
        maxlog = tl.maximum(maxlog, m)
    tl.store(S + pid, total)
    tl.store(M + pid, maxlog)


@triton.jit
def _reduce_log_kernel(S, M, OUT, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < BLOCK_SIZE
    s = tl.load(S + offs, mask=mask, other=0.0)
    m = tl.load(M + offs, mask=mask, other=float("-inf"))
    total = tl.sum(s)
    maxlog = tl.max(m)
    prod = tl.exp(total - maxlog) * tl.exp(maxlog)
    tl.store(OUT, prod)


@triton.jit
def _argmax_kernel(X, OUT, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < BLOCK_SIZE
    x = tl.load(X + offs, mask=mask, other=float("-inf"))
    val = tl.max(x)
    # single element (0-dim scalar): the max is always at index 0
    idx = tl.sum(tl.where(x == val, 1, 0)) - 1
    tl.store(OUT, idx)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n = x.numel()
        x = x.contiguous()
        if n == 0:
            return torch.empty((), dtype=torch.int64, device=x.device)

        # 1) per-program log-sum + max-log (fixed grid of 256, loop tiles)
        BLOCK = 1024
        S = torch.empty(256, dtype=x.dtype, device=x.device)
        M = torch.empty(256, dtype=x.dtype, device=x.device)
        _prod_log_kernel[(256,)](x, S, M, n, BLOCK_SIZE=BLOCK)

        # 2) reduce the 256 partial log-sums into the scalar product
        prod_out = torch.empty((), dtype=x.dtype, device=x.device)
        _reduce_log_kernel[(1,)](S, M, prod_out, BLOCK_SIZE=256)

        # 3) argmax over the scalar result
        arg_out = torch.empty((), dtype=torch.int64, device=x.device)
        _argmax_kernel[(1,)](prod_out, arg_out, BLOCK_SIZE=1)
        return arg_out
