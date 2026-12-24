import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_pow_kernel(X, Y, n_elements, exp_factor, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask, other=0.0).to(tl.float32)
    # Stable sigmoid computed directly in float32.
    neg = tl.exp2((-1.4426950408889634 * x))          # exp(-x) via exp2(-log2(e)*x)
    sig = tl.where(x >= 0.0, 1.0 / (1.0 + neg), neg / (neg + 1.0))
    # pow(sig, exp_factor); guard the tiny underflow tail so log(0) never yields NaN.
    lg = tl.log(tl.maximum(sig, 1e-38))
    val = tl.exp(exp_factor * lg)
    tl.store(Y + offsets, val.to(Y.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, exp_factor):
        super().__init__()
        self.input_size = input_size
        self.exp_factor = float(exp_factor)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sigmoid_pow_kernel[grid](x, out, n_elements, self.exp_factor, BLOCK_SIZE=BLOCK_SIZE)
        return out
