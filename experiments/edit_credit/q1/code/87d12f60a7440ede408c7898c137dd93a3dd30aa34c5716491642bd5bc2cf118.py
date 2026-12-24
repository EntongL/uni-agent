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
    # fmod(x, d) = x - trunc(x/d) * d, but fmod(inf, d) = NaN
    # For finite x: compute fmod normally
    # For inf/-inf: fmod is NaN, so isneginf is False
    is_inf = tl.abs(x) == tl.full([1], float('inf'), dtype=tl.float32)
    q = (x / dividend).to(tl.int32).to(tl.float32)
    y = x - q * dividend
    # Where x was inf, y should be NaN (not -inf)
    nan_val = tl.full([1], float('nan'), dtype=tl.float32)
    y = tl.where(is_inf, nan_val, y)
    neg_inf = tl.full([1], float('-inf'), dtype=tl.float32)
    result = (y == neg_inf)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _fmod_isneginf_kernel[grid](x, out, n, self.dividend, BLOCK=BLOCK)
        return out
