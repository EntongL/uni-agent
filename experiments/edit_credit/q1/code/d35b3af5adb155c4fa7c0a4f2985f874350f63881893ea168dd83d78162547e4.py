import torch
import triton
import triton.language as tl


@triton.jit
def _floor_max_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    xf = tl.floor(x)
    # masked-out lanes must not contribute; use -inf fill
    xf = tl.where(mask, xf, float("-inf"))
    m = tl.max(xf, 0)
    tl.store(OUT + pid, m)


@triton.jit
def _reduce_final(PARTIAL, OUT, NP, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < NP
    v = tl.load(PARTIAL + offs, mask=mask, other=float("-inf"))
    m = tl.max(v, 0)
    tl.store(OUT, m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        dtype = x.dtype
        BLOCK_SIZE = 1024
        NP = triton.cdiv(N, BLOCK_SIZE)
        partial = torch.empty((NP,), device=x.device, dtype=dtype)
        out = torch.empty((), device=x.device, dtype=dtype)
        _floor_max_kernel[(NP,)](x, partial, N, BLOCK_SIZE=BLOCK_SIZE)
        REDUCE_BLOCK = triton.next_power_of_2(max(NP, 1))
        # choose a power-of-two block at least NP, capped reasonably
        rb = 1
        while rb < NP:
            rb *= 2
        _reduce_final[(1,)](partial, out, NP, BLOCK_SIZE=rb)
        return out
