import torch
import triton
import triton.language as tl


@triton.jit
def _triu_polar_kernel(xp, yp, rp, ip, n, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(xp + row * n + offs, mask=mask)
    y = tl.load(yp + row * n + offs, mask=mask)
    colmask = (offs > row) & mask
    cmask = colmask.to(tl.float32)
    m = cmask * tl.abs(x)
    tl.store(rp + row * n + offs, m * tl.cos(y), mask=mask)
    tl.store(ip + row * n + offs, m * tl.sin(y), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x, y):
        dev = x.device
        n = x.shape[-1]
        re = torch.empty(x.shape, dtype=torch.float32, device=dev)
        im = torch.empty(x.shape, dtype=torch.float32, device=dev)
        _triu_polar_kernel[(n,)](x, y, re, im, n, BLOCK_SIZE=triton.next_power_of_2(n))
        return torch.complex(re, im)
