import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tanh_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # relu
    xr = tl.maximum(x, 0.0)
    # tanh(y) for y >= 0 computed via exp2 for stability:
    # tanh(y) = (e^{2y} - 1) / (e^{2y} + 1)
    # use exp(2y); y>=0 so exp(2y) in [1, inf)
    two_y = 2.0 * xr
    # stable tanh using exp of negative magnitude form:
    # tanh(y) = 1 - 2 / (e^{2y} + 1)   for y >= 0
    e = tl.exp(two_y)
    tanh_y = (e - 1.0) / (e + 1.0)
    # guard against overflow: for very large y, e -> inf, (inf-1)/(inf+1) = nan
    # clamp large values to 1.0
    big = xr > 20.0
    tanh_y = tl.where(big, 1.0, tanh_y)
    tl.store(OUT + offsets, tanh_y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        # grid must cover all elements; small tensor -> at least 1 program
        total_blocks = triton.cdiv(n_elements, BLOCK_SIZE)
        _relu_tanh_kernel[(total_blocks,)](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
