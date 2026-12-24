import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsumexp_kernel(x_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + row * cols + offs)
    m = tl.max(x)
    e = tl.exp(x - m)
    lse = m + tl.log(tl.sum(e))
    tl.store(out_ptr + row, lse)


@triton.jit
def _add_params_kernel(x_ptr, out_ptr, p0_ptr, p1_ptr, cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + row * cols + offs)
    m = tl.max(x)
    e = tl.exp(x - m)
    lse = m + tl.log(tl.sum(e))
    psum = tl.load(p0_ptr) + tl.load(p1_ptr)
    tl.store(out_ptr + row, lse + psum)


class ModelNew(nn.Module):
    def __init__(self, paramlist):
        super().__init__()
        self.paramlist = nn.ParameterList(paramlist)

    def forward(self, x):
        x = x.contiguous()
        n_rows, cols = x.shape
        out = torch.empty((n_rows,), dtype=x.dtype, device=x.device)
        _add_params_kernel[(n_rows,)](x, out, self.paramlist[0], self.paramlist[1], cols, BLOCK=cols)
        return out
