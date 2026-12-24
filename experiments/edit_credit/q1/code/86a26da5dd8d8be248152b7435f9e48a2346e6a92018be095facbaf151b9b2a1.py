import torch
import triton
import triton.language as tl


@triton.jit
def _sqdiff_kernel(X, Y, PART, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    y = tl.load(Y + offs, mask=mask, other=0.0)
    d = x - y
    tl.store(PART + pid, tl.sum(d * d, axis=0))


@triton.jit
def _final_kernel(PART, OUT, NPART: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < NPART
    part = tl.load(PART + offs, mask=mask, other=0.0)
    total = tl.sum(part, axis=0)
    dist = tl.sqrt(total)
    pi = 3.141592653589793
    arg = pi * dist
    s = tl.sin(arg)
    tl.store(OUT, s / arg)


def _num_warps(n):
    if n >= 32768:
        return 8
    if n >= 4096:
        return 4
    return 2


def _num_blocks(n):
    if n >= 131072:
        return 8192
    if n >= 16384:
        return 2048
    return 1024


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N = x.numel()
        dev = x.device
        out_dtype = torch.float64 if (x.dtype == torch.float64 or y.dtype == torch.float64) else torch.float32

        BLOCK_SIZE = _num_blocks(N)
        NPART = triton.cdiv(N, BLOCK_SIZE)
        part = torch.empty(NPART, dtype=out_dtype, device=dev)
        out = torch.empty((), dtype=out_dtype, device=dev)

        _sqdiff_kernel[(NPART,)](x, y, part, N, BLOCK_SIZE=BLOCK_SIZE, num_warps=_num_warps(N))

        BLOCK_OUT = 1024
        _final_kernel[(1,)](part, out, NPART=NPART, BLOCK_SIZE=BLOCK_OUT, num_warps=4)

        return out
