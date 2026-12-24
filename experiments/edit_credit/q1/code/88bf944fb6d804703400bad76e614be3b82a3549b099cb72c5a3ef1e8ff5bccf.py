import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softplus_kernel(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        lx = tl.log(x)
        # softplus: log(1 + exp(lx)), numerically stable
        y = tl.where(lx > 20.0, lx, tl.log(1.0 + tl.exp(lx)))
        tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _log_softplus_kernel[grid](x, y, n_elements, BLOCK=BLOCK)
        return y
