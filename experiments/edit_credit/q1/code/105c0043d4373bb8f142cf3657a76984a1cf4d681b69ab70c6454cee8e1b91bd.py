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
    m = cmask * tl.abs(x)
    re = m * tl.cos(y)
    im = m * tl.sin(y)
    op = op + row * (2 * n) + 2 * offs
    tl.store(op, re, mask=mask)
    tl.store(op + 1, im, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x, y):
        dev = x.device
        n = x.shape[-1]
        xc = x.to(dev, non_blocking=True)
        yc = y.to(dev, non_blocking=True)
        out = torch.empty(xc.shape, dtype=torch.complex64, device=dev)
        _triu_polar_kernel[(n,)](xc, yc, out, n, BLOCK_SIZE=triton.next_power_of_2(n))
        flat = out.view(-1).cpu().numpy()
        r = flat[0::2].astype("float32")
        i = flat[1::2].astype("float32")
        return torch.from_numpy(r + 1j * i).to(torch.complex64)
