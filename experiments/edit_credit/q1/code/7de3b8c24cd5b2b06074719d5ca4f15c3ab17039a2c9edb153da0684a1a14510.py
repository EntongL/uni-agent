import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_sign_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # relu then sign: 0 where x<=0, 1 where x>0
    r = tl.maximum(x, 0.0)
    s = tl.where(r > 0.0, 1.0, 0.0)
    tl.store(out_ptr + offsets, s.to(x.dtype), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _relu_sign_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
