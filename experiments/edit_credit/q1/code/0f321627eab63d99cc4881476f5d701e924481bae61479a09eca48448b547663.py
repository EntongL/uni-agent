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
    # SiLU(x) = x * sigmoid(x). stable sigmoid via branch on sign to avoid overflow in exp
    exp_neg = tl.exp(-x)
    sig_pos = 1.0 / (1.0 + exp_neg)          # stable when x >= 0
    exp_pos = tl.exp(x)
    sig_neg = exp_pos / (1.0 + exp_pos)      # stable when x < 0
    sig = tl.where(x >= 0, sig_pos, sig_neg)
    silu = x * sig
    # log10(silu) = log(silu) / ln(10);  1/ln(10) = log10(e) = 0.4342944819032518
    INV_LN10: tl.constexpr = 0.4342944819032518
    out = tl.log(silu) * INV_LN10
    tl.store(OUT + offsets, out, mask=mask)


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
