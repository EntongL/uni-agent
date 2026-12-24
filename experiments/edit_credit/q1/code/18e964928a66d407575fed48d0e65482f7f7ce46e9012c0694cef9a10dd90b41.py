import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_log1p_kernel(X_PTR, OUT_PTR, n_elements,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_PTR + offsets, mask=mask)
    y = tl.sqrt(x)
    y = tl.math.log1p(y)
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
        _sqrt_log1p_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
