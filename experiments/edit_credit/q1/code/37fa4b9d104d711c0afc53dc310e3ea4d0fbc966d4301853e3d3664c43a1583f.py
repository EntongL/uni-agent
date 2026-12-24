import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_log10_kernel(X, OUT, total_elems, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elems
    x = tl.load(X + offsets, mask=mask)
    # SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x))
    # use stable sigmoid
    x_silu = x / (1.0 + tl.exp(-x))
    # log10(x_silu) = log(x_silu) / log(10)
    LOG1E = 0.4342944819032518
    res = tl.log(x_silu) * LOG1E
    tl.store(OUT + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        total_elems = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elems, BLOCK_SIZE),)
        _silu_log10_kernel[grid](x, out, total_elems, BLOCK_SIZE=BLOCK_SIZE)
        return out
