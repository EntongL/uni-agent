import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_mul_kernel(X, Y, M, n_elements, BLOCK_SIZE: tl.constexpr, THRESHOLD: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # softplus with default beta=1, threshold=20
    # sp = where(x > threshold, x, log(1 + exp(x)))
    # numerically stable: for x > 0: x + log1p(exp(-x)); else log1p(exp(x))
    ex = tl.exp(x)
    sp = tl.log(1.0 + ex)
    sp = tl.where(x > THRESHOLD, x, sp)
    y = sp * M
    tl.store(Y + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, multiplier):
        super(ModelNew, self).__init__()
        self.multiplier = multiplier

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        M = float(self.multiplier)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_mul_kernel[grid](x, y, M, n_elements, BLOCK_SIZE=BLOCK_SIZE, THRESHOLD=20.0)
        return y
