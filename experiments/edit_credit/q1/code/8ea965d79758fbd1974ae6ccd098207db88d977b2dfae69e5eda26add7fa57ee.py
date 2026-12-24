import torch
import triton
import triton.language as tl


@triton.jit
def _std_div(x_ptr, out_ptr, M, N, inv_dof, REDUCE_M: tl.constexpr, BLOCK: tl.constexpr):
    if REDUCE_M:
        # reduce over dim0 (rows): one program per column j
        j = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < M
        ptrs = x_ptr + offs * N + j
        x = tl.load(ptrs, mask=mask, other=0.0)
        cnt = M
        mean = tl.sum(x, 0) / cnt
        xc = tl.where(mask, x - mean, 0.0)
        var = tl.sum(xc * xc, 0) * inv_dof
        std = tl.sqrt(var)
        r = tl.where(mask, x / std, 0.0)
        tl.store(out_ptr + offs * N + j, r, mask=mask)
    else:
        # reduce over dim1 (cols): one program per row i
        i = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < N
        ptrs = x_ptr + i * N + offs
        x = tl.load(ptrs, mask=mask, other=0.0)
        cnt = N
        mean = tl.sum(x, 0) / cnt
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
        reduce_m = (self.dim == 0)
        if reduce_m:
            reduce_len = M
            grid = N
            block = triton.next_power_of_2(M)
        else:
            reduce_len = N
            grid = M
            block = triton.next_power_of_2(N)
        dof = reduce_len - 1 if self.unbiased else reduce_len
        inv_dof = 1.0 / dof
        _std_div[(grid,)](x, out, M, N, inv_dof, REDUCE_M=reduce_m, BLOCK=block)
        return out
