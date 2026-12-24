import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_log10_kernel(X, OUT, total_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements
    x = tl.load(X + offsets, mask=mask)
    # SiLU(x) = x * sigmoid(x)
    sigmoid_x = tl.sigmoid(x)
    silu_x = x * sigmoid_x
    # log10(silu_x) = ln(silu_x) / ln(10)
    LOG1E = 1.4426950408889634  # 1 / ln(2); use ln form below for clarity
    ln10 = 2.302585092994046
    res = tl.log(silu_x) / ln10
    tl.store(OUT + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x, dtype=torch.float32)
        total_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)
        _silu_log10_kernel[grid](x, out, total_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
