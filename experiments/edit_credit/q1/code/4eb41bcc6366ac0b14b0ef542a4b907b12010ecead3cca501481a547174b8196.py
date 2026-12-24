import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_isinf_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        x = tl.maximum(x, 0.0)
        y = (x == float("inf")) | (x == float("-inf"))
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x, dtype=torch.bool)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _relu_isinf_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
