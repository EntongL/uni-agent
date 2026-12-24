import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_round_kernel(x_ptr, out_ptr, N, dim, unbiased, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    # x is 2D [M, N]; dim is the reduction axis
    if dim == 0:
        # reduce along axis 0, output shape [N]
        # each program handles one column
        col = row
        offs = tl.arange(0, BLOCK)
        mask = offs < N
        # load column: x[m, col] for m in [0, M)
        # M is the other dim; we loop over it
        M = tl.num_programs(0)  # not reliable; use a passed value instead
        # Instead we pass M via a scalar; but kernel only has N. Use x_ptr shape.
        # We'll handle dim==0 by looping over rows using a large bound.
        # Simpler: handle only dim==1 here; dim==0 handled by separate path.
        pass
    else:
        # reduce along axis 1, output shape [M]
        # each program handles one row
        m = row
        offs = tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_ptr + m * N + offs, mask=mask, other=0.0)
        mean = tl.sum(x) / N
        diff = x - mean
        var = tl.sum(diff * diff)
        if unbiased:
            var = var / (N - 1)
        else:
            var = var / N
        std = tl.sqrt(var)
        result = tl.round(std)
        tl.store(out_ptr + m, result)


@triton.jit
def _std_round_kernel_dim0(x_ptr, out_ptr, M, N, unbiased, BLOCK: tl.constexpr):
    # reduce along axis 0, output shape [N]
    col = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < M
    x = tl.load(x_ptr + offs * N + col, mask=mask, other=0.0)
    mean = tl.sum(x) / M
    diff = x - mean
    var = tl.sum(diff * diff)
    if unbiased:
        var = var / (M - 1)
    else:
        var = var / M
    std = tl.sqrt(var)
    result = tl.round(std)
    tl.store(out_ptr + col, result)


class ModelNew(nn.Module):
    def __init__(self, dim, unbiased):
        super().__init__()
        self.dim = dim
        self.unbiased = unbiased

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((N,) if self.dim == 0 else (M,), dtype=x.dtype, device=x.device)
        BLOCK = 256
        if self.dim == 0:
            grid = (N,)
            _std_round_kernel_dim0[grid](x, out, M, N, self.unbiased, BLOCK=BLOCK)
        else:
            grid = (M,)
            _std_round_kernel[grid](x, out, N, self.dim, self.unbiased, BLOCK=BLOCK)
        return out
