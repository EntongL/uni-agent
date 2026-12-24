import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_isinf_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, nprog * BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.where(x > 0, x, 0.0)
        is_inf = (y == float("inf")) | (y == float("-inf"))
        tl.store(out_ptr + offsets, is_inf, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n_elements = x.numel()
        out = torch.empty_like(x)
        grid = (256,)
        BLOCK = 1024
        _relu_isinf_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
