import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(X, Y, OUT, N, BLOCK: tl.constexpr):
    # Compute squared Frobenius distance: sum((x - y)^2)
    total = 0.0
    off = tl.program_id(0) * BLOCK
    while off < N:
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        xv = tl.load(X + idx, mask=mask)
        yv = tl.load(Y + idx, mask=mask)
        diff = xv - yv
        total += tl.sum(diff * diff)
        off += BLOCK
    distance = tl.sqrt(total)
    # torch.sinc(z) = sin(pi * z) / (pi * z), sinc(0) = 1
    pi = 3.14159265358979323846
    z = pi * distance
    result = tl.sin(z) / z
    tl.store(OUT, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty((), device=x.device, dtype=x.dtype)
        n = x.numel()
        BLOCK = 8192
        grid = (1,)
        _dist_sinc_kernel[grid](x, y, out, n, BLOCK)
        return out
