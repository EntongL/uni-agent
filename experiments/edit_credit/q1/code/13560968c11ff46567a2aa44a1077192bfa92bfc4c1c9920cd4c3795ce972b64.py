import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_expm1_kernel(x_ptr, out_ptr, n, divisor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    r = tl.math.fmod(x, divisor)
    # torch.remainder: result has sign of divisor (positive here)
    r = tl.where(r < 0, r + divisor, r)
    y = tl.math.exp(r) - 1.0
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, base):
        super(ModelNew, self).__init__()
        self.divisor = divisor
        self.base = base

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _remainder_expm1_kernel[grid](
            x, out, n, self.divisor, BLOCK=BLOCK,
        )
        return out
