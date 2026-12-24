import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fmod_isneginf_kernel(x_ptr, out_ptr, n, dividend, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    q = (x / dividend).to(tl.int32).to(tl.float32)
    y = x - q * dividend
    result = tl.isneginf(y)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _fmod_isneginf_kernel[grid](x, out, n, self.dividend, BLOCK=BLOCK)
        return out
