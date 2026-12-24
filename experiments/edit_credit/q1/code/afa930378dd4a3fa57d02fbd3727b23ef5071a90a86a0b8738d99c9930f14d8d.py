import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_expm1_kernel(x_ptr, out_ptr, divisor, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # torch.remainder: result has sign of divisor (positive here)
    r = x - tl.floor(x / divisor) * divisor
    y = tl.exp(r) - 1
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, base):
        super(ModelNew, self).__init__()
        self.divisor = divisor
        self.base = base

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(N, BLOCK),)
        _remainder_expm1_kernel[grid](x, out, self.divisor, N, BLOCK=BLOCK)
        return out
