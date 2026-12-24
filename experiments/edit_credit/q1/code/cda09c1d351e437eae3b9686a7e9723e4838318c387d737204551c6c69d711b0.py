import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _double_sigmoid_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, npg * BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        s1 = tl.sigmoid(x)
        s2 = tl.sigmoid(s1)
        tl.store(out_ptr + offsets, s2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        grid = (256,)
        _double_sigmoid_kernel[grid](x, out, n_elements, BLOCK=1024)
        return out
