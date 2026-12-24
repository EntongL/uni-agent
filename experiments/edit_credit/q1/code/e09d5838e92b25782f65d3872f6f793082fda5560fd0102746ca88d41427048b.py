import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _double_sigmoid_kernel(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        s1 = tl.sigmoid(x)
        s2 = tl.sigmoid(s1)
        tl.store(y_ptr + offs, s2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1024
        grid = (256,)
        _double_sigmoid_kernel[grid](x, y, n, BLOCK=BLOCK)
        return y
