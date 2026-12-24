import torch
import triton
import triton.language as tl


@triton.jit
def _partial_kernel(X, Y, PART, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    xv = tl.load(X + offs, mask=mask, other=0.0)
    yv = tl.load(Y + offs, mask=mask, other=0.0)
    d = xv - yv
    s = tl.sum(d * d)
    tl.store(PART + pid, s)


@triton.jit
def _reduce_kernel(PART, OUT, P, BLOCK_P: tl.constexpr):
    offs = tl.arange(0, BLOCK_P)
    mask = offs < P
    vals = tl.load(PART + offs, mask=mask, other=0.0)
    s = tl.sum(vals)
    dist = tl.sqrt(s)
    pi = 3.141592653589793
    z = pi * dist
    nz = tl.where(z == 0.0, 1.0, z)
    val = tl.sin(z) / nz
    val = tl.where(z == 0.0, 1.0, val)
    tl.store(OUT, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        n_elem = x.numel()
        BLOCK_SIZE = 1024
        P = (n_elem + BLOCK_SIZE - 1) // BLOCK_SIZE
        if P > 65535:
            P = 65535
            BLOCK_SIZE = (n_elem + P - 1) // P
            BLOCK_SIZE = 1 << (BLOCK_SIZE - 1).bit_length()
        dev = x.device
        part = torch.empty((P,), device=dev, dtype=torch.float32)
        out = torch.empty((), device=dev, dtype=torch.float32)
        _partial_kernel[(P,)](x, y, part, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        BLOCK_P = max(1, P)
        BLOCK_P = 1 << (BLOCK_P - 1).bit_length()
        _reduce_kernel[(1,)](part, out, P, BLOCK_P=BLOCK_P)
        return out
