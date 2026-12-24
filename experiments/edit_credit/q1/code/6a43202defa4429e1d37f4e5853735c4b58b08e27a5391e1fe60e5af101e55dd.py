import torch
import triton
import triton.language as tl


@triton.jit
def _dist_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    start = pid * BLOCK_SIZE
    offs = start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    d = x - y
    tl.store(out_ptr + pid, tl.sum(d * d))


@triton.jit
def _reduce_kernel(partial_ptr, out_ptr, nb, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < nb
    val = tl.load(partial_ptr + offs, mask=mask, other=0.0)
    total = tl.sum(val)
    tl.store(out_ptr, tl.sqrt(total))


@triton.jit
def _sinc_kernel(dist_ptr, out_ptr):
    d = tl.load(dist_ptr)
    PI = 3.14159265358979323846
    tl.store(out_ptr, tl.sin(PI * d) / (PI * d))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        n = x.numel()
        dev = x.device
        dt = x.dtype
        BLOCK_SIZE = 1024
        nb = triton.cdiv(n, BLOCK_SIZE)
        partial = torch.empty(nb, device=dev, dtype=dt)
        _dist_kernel[(nb,)](x, y, partial, n, BLOCK_SIZE=BLOCK_SIZE)
        dist = torch.empty((), device=dev, dtype=dt)
        RBLOCK = 1024
        _reduce_kernel[(triton.cdiv(nb, RBLOCK),)](partial, dist, nb, BLOCK_SIZE=RBLOCK)
        out = torch.empty((), device=dev, dtype=dt)
        _sinc_kernel[(1,)](dist, out)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    y = torch.randn(64, 128)
    return [x, y]


def get_init_inputs():
    return []
