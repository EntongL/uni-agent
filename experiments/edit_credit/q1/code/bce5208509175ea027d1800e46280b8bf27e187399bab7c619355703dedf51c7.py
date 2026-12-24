import torch
import triton
import triton.language as tl


@triton.jit
def _median_dim0_kernel(x_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    # median along dim 0: for each column j, gather x[:, j]
    j = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    vals = tl.load(x_ptr + offs * N + j, mask=offs < M, other=float('inf'))
    sorted_vals = tl.sort(vals)
    mid = (M - 1) // 2
    idx = tl.arange(0, BLOCK)
    med = tl.sum(tl.where(idx == mid, sorted_vals, 0.0))
    tl.store(out_ptr + j, med)


@triton.jit
def _median_dim1_kernel(x_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    # median along dim 1: for each row i, gather x[i, :]
    i = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    vals = tl.load(x_ptr + i * N + offs, mask=offs < N, other=float('inf'))
    sorted_vals = tl.sort(vals)
    mid = (N - 1) // 2
    idx = tl.arange(0, BLOCK)
    med = tl.sum(tl.where(idx == mid, sorted_vals, 0.0))
    tl.store(out_ptr + i, med)


@triton.jit
def _ge_dim0_kernel(x_ptr, med_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    m = tl.load(med_ptr + offs, mask=mask, other=0.0)
    res = (x >= m).to(x.dtype)
    tl.store(out_ptr + row * N + offs, res, mask=mask)


@triton.jit
def _ge_dim1_kernel(x_ptr, med_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    m = tl.load(med_ptr + row)
    res = (x >= m).to(x.dtype)
    tl.store(out_ptr + row * N + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, median_dim=0):
        super(ModelNew, self).__init__()
        self.median_dim = median_dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        med = torch.empty((max(M, N),), device=x.device, dtype=x.dtype)
        out = torch.empty_like(x)
        if self.median_dim == 0:
            _median_dim0_kernel[(N,)](x, med, M, N, BLOCK=triton.next_power_of_2(M))
            _ge_dim0_kernel[(M,)](x, med, out, M, N, BLOCK=triton.next_power_of_2(N))
        else:
            _median_dim1_kernel[(M,)](x, med, M, N, BLOCK=triton.next_power_of_2(N))
            _ge_dim1_kernel[(M,)](x, med, out, M, N, BLOCK=triton.next_power_of_2(N))
        return out
