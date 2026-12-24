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
def _add_params_kernel(lse_ptr, out_ptr, param_ptr, n_params):
    row = tl.program_id(0)
    psum = tl.zeros((), dtype=tl.float32)
    for i in range(0, n_params):
        psum += tl.load(param_ptr + i)
    val = tl.load(lse_ptr + row) + psum
    tl.store(out_ptr + row, val)


class ModelNew(nn.Module):
    def __init__(self, paramlist):
        super().__init__()
        self.paramlist = nn.ParameterList(paramlist)

    def forward(self, x):
        x = x.contiguous()
        n_rows, cols = x.shape
        lse = torch.empty((n_rows,), dtype=x.dtype, device=x.device)
        _logsumexp_kernel[(n_rows,)](x, lse, cols, BLOCK=cols)

        params = torch.stack([p.reshape(-1)[0] for p in self.paramlist])
        n_params = params.numel()
        out = torch.empty((n_rows,), dtype=x.dtype, device=x.device)
        _add_params_kernel[(n_rows,)](lse, out, params, n_params)
        return out
