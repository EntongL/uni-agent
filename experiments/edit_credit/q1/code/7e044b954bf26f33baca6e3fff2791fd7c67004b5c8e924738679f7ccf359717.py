import torch
import triton
import triton.language as tl


@triton.jit
def _sinc_kernel(X, Y, PART, OUT, n_elem, P, BLOCK: tl.constexpr, BLOCK_P: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    xv = tl.load(X + offs, mask=mask, other=0.0)
    yv = tl.load(Y + offs, mask=mask, other=0.0)
    d = xv - yv
    s = tl.sum(d * d)
    tl.store(PART + pid, s)
    tl.debug_barrier()

    if pid == 0:
        po = tl.arange(0, BLOCK_P)
        pmask = po < P
        vals = tl.load(PART + po, mask=pmask, other=0.0)
        total = tl.sum(vals)
        dist = tl.sqrt(total)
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
        BLOCK = 128
        P = (n_elem + BLOCK - 1) // BLOCK
        dev = x.device
        part = torch.empty((P,), device=dev, dtype=torch.float32)
        out = torch.empty((), device=dev, dtype=torch.float32)
        BLOCK_P = 1 << (P - 1).bit_length()
        _sinc_kernel[(P,)](x, y, part, out, n_elem, P, BLOCK=BLOCK, BLOCK_P=BLOCK_P)
        return out
