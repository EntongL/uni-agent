import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_tanh_kernel(X_PTR, OUT_PTR, n_elements,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_PTR + offsets, mask=mask)
    # log2(x) = ln(x) / ln(2)
    log2_x = tl.log(x) * 1.4426950408889634
    # tanh via exp
    y = tl.math.tanh(log2_x)
    tl.store(OUT_PTR + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log2_tanh_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
