import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_div_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for start in range(pid * BLOCK, n, num_progs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.load(y_ptr + offs, mask=mask)
        res = x * y / y
        tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        n = x.numel()
        out = torch.empty_like(x)
        BLOCK = 1024
        grid = (256,)
        _mul_div_kernel[grid](x, y, out, n, BLOCK=BLOCK)
        return out.view(x.shape)
