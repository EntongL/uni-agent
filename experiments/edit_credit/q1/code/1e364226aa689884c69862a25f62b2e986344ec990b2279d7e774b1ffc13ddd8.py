import torch
import triton
import triton.language as tl


@triton.jit
def _sinc_kernel(X, Y, OUT, n_elem, NPROG, STRIDE, CHUNK: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * STRIDE
    s = tl.zeros((), dtype=tl.float32)
    for start in tl.range(base, n_elem, CHUNK):
        offs = start + tl.arange(0, CHUNK)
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
        dev = x.device
        out = torch.empty((), device=dev, dtype=torch.float32)
        CHUNK = 128
        for NPROG in (1, 2, 4, 8, 16, 32, 64, 128, 256):
            STRIDE = (n_elem + NPROG - 1) // NPROG
            base = (NPROG - 1) * STRIDE
            end = min(base + STRIDE, n_elem)
            iters = (end - base + CHUNK - 1) // CHUNK if end > base else 0
            if iters <= 64:
                break
        _sinc_kernel[(NPROG,)](x, y, out, n_elem, NPROG, STRIDE, CHUNK=CHUNK)
        return out
