import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_logical_and_kernel(x_ptr, y_ptr, out_ptr, N, BLOCK: tl.constexpr):
    start = tl.program_id(0) * BLOCK
    num_prog = tl.num_programs(0)
    for base in range(start, N, num_prog * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        y = tl.load(y_ptr + offs, mask=mask, other=0.0)
        x = tl.minimum(tl.maximum(x, 0.0), 6.0)
        result = (x > 0) & (y > 0)
        tl.store(out_ptr + offs, result.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 1024
        grid = (256,)
        _relu6_logical_and_kernel[grid](x, y, out, N, BLOCK=BLOCK)
        return out
