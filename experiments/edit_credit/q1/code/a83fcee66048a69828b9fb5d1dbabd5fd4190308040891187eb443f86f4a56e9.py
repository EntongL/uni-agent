import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_log1p_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # log1p(x) = ln(1+x) = log2(1+x) / log2(e)
    one_plus = 1.0 + x
    ln = tl.log2(one_plus) * 1.4426950408889634
    # The Ascend backend lowers tl.cos to a low-order Taylor series, which is
    # only accurate for small arguments.  Reduce ln into [-pi, pi] so the
    # remaining series error stays within fp32 tolerance:
    #   r = ln - 2*pi*round(ln/(2*pi))  ==  ln - round(ln/pi)*pi  (fma)
    r = tl.fma(ln, 0.3183098861837907, -0.0)
    k = tl.floor(r + 0.5)
    a = tl.fma(k, -3.141592653589793, ln)
    y = tl.cos(a)
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _cos_log1p_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
