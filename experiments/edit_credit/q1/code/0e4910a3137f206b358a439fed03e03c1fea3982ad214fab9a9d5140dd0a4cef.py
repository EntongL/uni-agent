import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X, P, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=1.0)
    p = tl.prod(x)
    tl.store(P + pid, p)


@triton.jit
def _reduce_prod_kernel(P, OUT, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < BLOCK_SIZE
    p = tl.load(P + offs, mask=mask, other=1.0)
    prod = tl.prod(p)
    tl.store(OUT, prod)


@triton.jit
def _argmax_kernel(X, OUT, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < BLOCK_SIZE
    x = tl.load(X + offs, mask=mask, other=float("-inf"))
    val = tl.max(x)
    idx = tl.argmax(x)
    tl.store(OUT, idx)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n = x.numel()
        x = x.contiguous()
        if n == 0:
            prod_out = torch.empty((), dtype=x.dtype, device=x.device)
            arg_out = torch.empty((), dtype=torch.int64, device=x.device)
            return arg_out

        # 1) per-program partial products (fixed grid of 256, loop tiles)
        BLOCK = 1024
        P = torch.empty(256, dtype=x.dtype, device=x.device)
        _prod_kernel[(256,)](x, P, n, BLOCK_SIZE=BLOCK)

        # 2) reduce the 256 partial products into a single scalar
        prod_out = torch.empty((), dtype=x.dtype, device=x.device)
        _reduce_prod_kernel[(1,)](P, prod_out, BLOCK_SIZE=256)

        # 3) argmax over the scalar result
        arg_out = torch.empty((), dtype=torch.int64, device=x.device)
        _argmax_kernel[(1,)](prod_out, arg_out, BLOCK_SIZE=1)
        return arg_out
