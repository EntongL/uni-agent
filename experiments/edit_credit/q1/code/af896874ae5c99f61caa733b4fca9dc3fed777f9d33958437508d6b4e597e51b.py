import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_expm1_kernel(X, OUT, divisor, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    dv = tl.full((), divisor, dtype=x.dtype)
    r = x - dv * tl.floor(x / dv)
    y = tl.exp(r) - 1.0
    tl.store(OUT + offsets, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, base):
        super(ModelNew, self).__init__()
        self.divisor = divisor
        self.base = base

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _remainder_expm1_kernel[grid](x, out, self.divisor, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
