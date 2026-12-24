import torch
import triton
import triton.language as tl


@triton.jit
def _std_div_dim0(x_ptr, out_ptr, M, N, inv_dof, BLOCK: tl.constexpr):
    # Reduce over dim0 (rows). One program per column j.
    j = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < M
    ptrs = x_ptr + offs * N + j
    x = tl.load(ptrs, mask=mask, other=0.0)
    mean = tl.sum(x, 0) / M
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, 0) * inv_dof
    std = tl.sqrt(var)
    r = tl.where(mask, x / std, 0.0)
    tl.store(out_ptr + offs * N + j, r, mask=mask)


@triton.jit
def _std_div_dim1(x_ptr, out_ptr, M, N, inv_dof, BLOCK: tl.constexpr):
    # Reduce over dim1 (cols). One program per row i.
    i = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    ptrs = x_ptr + i * N + offs
    x = tl.load(ptrs, mask=mask, other=0.0)
    mean = tl.sum(x, 0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, 0) * inv_dof
    std = tl.sqrt(var)
    r = tl.where(mask, x / std, 0.0)
    tl.store(out_ptr + i * N + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, unbiased):
        super().__init__()
        self.dim = dim
        self.unbiased = unbiased

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        if self.unbiased:
            if self.dim == 0:
                dof = M - 1
            else:
                dof = N - 1
        else:
            if self.dim == 0:
                dof = M
            else:
                dof = N
        inv_dof = 1.0 / dof
        if self.dim == 0:
            block = max(triton.next_power_of_2(M), 16)
            _std_div_dim0[(N,)](x, out, M, N, inv_dof, BLOCK=block)
        else:
            block = max(triton.next_power_of_2(N), 16)
            _std_div_dim1[(M,)](x, out, M, N, inv_dof, BLOCK=block)
        return out
