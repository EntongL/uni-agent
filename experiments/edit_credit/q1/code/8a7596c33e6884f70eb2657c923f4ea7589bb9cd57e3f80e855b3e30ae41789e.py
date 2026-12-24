import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_isinf_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        y = tl.where(x > 0, x, 0.0)
        is_inf = (y == float('inf')) | (y == -float('inf'))
        tl.store(out_ptr + idx, is_inf, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        grid = (256,)
        _relu_isinf_kernel[grid](x, out, n_elements, BLOCK=1024, num_warps=4)
        return out
