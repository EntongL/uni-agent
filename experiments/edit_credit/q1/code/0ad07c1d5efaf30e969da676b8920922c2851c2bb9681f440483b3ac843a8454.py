import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_cos_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.cos(tl.log(x + 1.0))
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = max(1, triton.next_power_of_2(n_elements))
        grid = (1,)
        _log1p_cos_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
