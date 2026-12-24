import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softplus_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for base in range(pid * BLOCK, n, num * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask)
        lx = tl.log(x)
        # softplus: log(1 + exp(lx)), numerically stable
        res = tl.where(lx > 20.0, lx, tl.log(1.0 + tl.exp(lx)))
        tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        x_flat = x.reshape(-1)
        out_flat = out.reshape(-1)
        grid = (256,)
        _log_softplus_kernel[grid](x_flat, out_flat, n, BLOCK=1024)
        return out
