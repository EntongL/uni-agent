import torch
import triton
import triton.language as tl


@triton.jit
def _log2_rem2_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    lg = tl.log2(x)
    r = lg - tl.floor(lg / 2.0) * 2.0
    tl.store(OUT + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        if n == 0:
            return out
        xflat = x.reshape(-1)
        oflat = out.reshape(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _log2_rem2_kernel[grid](xflat, oflat, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
