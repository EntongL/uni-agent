import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_log1p_kernel(X, OUT, divisor, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_off = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block_off < n_elements
    x = tl.load(X + block_off, mask=mask)
    # torch.remainder(x, divisor): result has sign of divisor (positive here),
    # remainder = x - floor(x / divisor) * divisor
    xd = x.to(tl.float64)
    dv = divisor.to(tl.float64)
    rem = xd - tl.floor(xd / dv) * dv
    rem = rem.to(x.dtype)
    y = tl.log(rem + 1.0)
    tl.store(OUT + block_off, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divisor, base):
        super().__init__()
        self.input_size = input_size
        self.divisor = divisor
        self.base = base

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _remainder_log1p_kernel[grid](x, out, self.divisor, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
