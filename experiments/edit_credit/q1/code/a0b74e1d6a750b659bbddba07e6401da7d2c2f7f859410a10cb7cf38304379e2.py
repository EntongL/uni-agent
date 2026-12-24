import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_log10_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # SiLU(x) = x * sigmoid(x)
    # sigmoid(x) = 1 / (1 + exp(-x))
    # For x in [0, 1]: use exp(-x) directly (stable since -x in [-1, 0])
    neg_x = -x
    exp_neg_x = tl.math.exp(neg_x)
    denom = 1.0 + exp_neg_x
    sigmoid_x = 1.0 / denom
    silu_x = x * sigmoid_x
    # log10(silu_x) = ln(silu_x) / ln(10)
    # ln(10) = 2.302585092994046
    LN10: tl.constexpr = 2.302585092994046
    ln_silu = tl.math.log(silu_x)
    res = ln_silu / LN10
    tl.store(OUT + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _silu_log10_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
