import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_leakyrelu_clamp_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for off in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        gelu = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))
        y = tl.where(gelu > 0, gelu, 0.01 * gelu)
        y = tl.minimum(tl.maximum(y, 0.0), 1.0)
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _gelu_leakyrelu_clamp_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
