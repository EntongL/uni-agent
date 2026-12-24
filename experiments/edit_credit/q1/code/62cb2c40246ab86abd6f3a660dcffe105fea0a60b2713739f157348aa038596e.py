import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bias_relu_kernel(
    X, BIAS, OUT,
    rows, cols,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < (rows * cols)
    r = offs // cols
    c = offs % cols
    x = tl.load(X + offs, mask=mask)
    b = tl.load(BIAS + c, mask=mask)
    y = tl.maximum(x + b, 0.0)
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        rows = x.shape[0]
        cols = x.shape[1]
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        total = rows * cols
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _bias_relu_kernel[grid](x, self.bias, out, rows, cols, BLOCK_SIZE=BLOCK_SIZE)
        return out
