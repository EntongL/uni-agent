import torch
import triton
import triton.language as tl


@triton.jit
def _rem_expm1_kernel(x_ptr, out_ptr, divisor, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    r = tl.fmod(x, divisor)
    # torch.remainder: result has sign of divisor (positive here)
    r = tl.where(r < 0, r + divisor, r)
    y = tl.exp(r) - 1.0
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, base):
        super().__init__()
        self.divisor = divisor
        self.base = base

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _rem_expm1_kernel[grid](x, out, self.divisor, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
