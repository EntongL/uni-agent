import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softplus_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    np_ = tl.num_programs(0)
    for base in range(pid * BLOCK, n, np_ * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask)
        lx = tl.log(x)
        # softplus(lx) = log(1 + exp(lx)), stable
        y = tl.where(lx > 20.0, lx, tl.log(1.0 + tl.exp(lx)))
        tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n = x.numel()
        y = torch.empty_like(x)
        if n > 0:
            BLOCK = 1024
            grid = (256,)
            _log_softplus_kernel[grid](x, y, n, BLOCK=BLOCK)
        return y
