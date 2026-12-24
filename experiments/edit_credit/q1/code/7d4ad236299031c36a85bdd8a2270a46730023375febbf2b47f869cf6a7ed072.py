import torch
import triton
import triton.language as tl


@triton.jit
def _triu_polar_kernel(xp, yp, op, n, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(xp + row * n + offs, mask=mask)
    y = tl.load(yp + row * n + offs, mask=mask)
    cmask = ((offs > row) & mask).to(tl.float32)
    mag = cmask * tl.abs(x)
    z = mag * tl.cos(y) + (mag * tl.sin(y)) * 1j
    tl.store(op + row * n + offs, z, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x, y):
        dev = x.device
        xc = x.to(dev)
        yc = y.to(dev)
        n = xc.shape[-1]
        out = torch.empty(xc.shape, dtype=torch.complex64, device=dev)
        _triu_polar_kernel[(n,)](xc, yc, out, n, BLOCK_SIZE=triton.next_power_of_2(n))
        return out
