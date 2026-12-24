import torch
import triton
import triton.language as tl


@triton.jit
def _sinc_kernel(X, Y, OUT, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_prog = tl.num_programs(0)

    s = tl.zeros((), dtype=tl.float32)
    for start in tl.range(pid * BLOCK_SIZE, n_elem, num_prog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elem
        xv = tl.load(X + offs, mask=mask, other=0.0)
        yv = tl.load(Y + offs, mask=mask, other=0.0)
        d = xv - yv
        s += tl.sum(d * d)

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
        BLOCK_SIZE = 128
        out = torch.empty((), device=x.device, dtype=x.dtype)
        grid = (256,)
        _sinc_kernel[grid](x, y, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out
