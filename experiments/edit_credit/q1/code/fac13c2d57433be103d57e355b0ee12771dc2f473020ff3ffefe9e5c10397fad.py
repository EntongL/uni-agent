import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softplus_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for start in range(pid * BLOCK, n, num * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask)
        lx = tl.log(x)
        # softplus: log(1 + exp(lx))
        out = tl.log(1.0 + tl.exp(lx))
        tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1024
        grid = (256,)
        _log_softplus_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
