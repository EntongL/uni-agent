import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_log_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block_offsets < n_elements
    x = tl.load(X + block_offsets, mask=mask)
    x = tl.sqrt(x)
    x = tl.log(x)
    tl.store(OUT + block_offsets, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sqrt_log_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
