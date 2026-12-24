import torch
import triton
import triton.language as tl


@triton.jit
def _log2_fmod_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    y = tl.log2(x)
    # fmod(y, 2) = y - floor(y / 2) * 2  (y = log2(x) >= 0 for positive x)
    f = tl.floor(y / 2.0) * 2.0
    y = y - f
    tl.store(OUT + offs, y, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        if n == 0:
            return out
        BLOCK_SIZE = _next_pow2(n)
        if BLOCK_SIZE > 4096:
            BLOCK_SIZE = 4096
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _log2_fmod_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
