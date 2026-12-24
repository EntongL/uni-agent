import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _remainder_elu_kernel(x_ptr, out_ptr, n, divisor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    r = tl.math.fmod(x, divisor)
    # torch.remainder: result has sign of divisor (positive here)
    r = tl.where(r < 0, r + divisor, r)
    # ELU: x if x > 0 else alpha * (exp(x) - 1), alpha = 1
    y = tl.where(r > 0, r, tl.exp(r) - 1)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, divisor):
        super().__init__()
        self.input_size = input_size
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _remainder_elu_kernel[grid](x, out, n, self.divisor, BLOCK=BLOCK)
        return out
