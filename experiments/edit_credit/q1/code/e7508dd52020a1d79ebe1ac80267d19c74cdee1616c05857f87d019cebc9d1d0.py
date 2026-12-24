import torch
import triton
import triton.language as tl


@triton.jit
def _ge_median_dim0_kernel(x_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    # median along dim 0: for each column j, gather x[:, j], find median,
    # then compare the whole column against it and store.
    j = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < M
    vals = tl.load(x_ptr + offs * N + j, mask=mask, other=float('inf'))
    sorted_vals = tl.sort(vals)
    mid = (M - 1) // 2
    idx = tl.arange(0, BLOCK)
    med = tl.sum(tl.where(idx == mid, sorted_vals, 0.0))
    res = (vals >= med).to(vals.dtype)
    tl.store(out_ptr + offs * N + j, res, mask=mask)


@triton.jit
def _ge_median_dim1_kernel(x_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    # median along dim 1: for each row i, gather x[i, :], find median,
    # then compare the whole row against it and store.
    i = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(x_ptr + i * N + offs, mask=mask, other=float('inf'))
    sorted_vals = tl.sort(vals)
    mid = (N - 1) // 2
    idx = tl.arange(0, BLOCK)
    med = tl.sum(tl.where(idx == mid, sorted_vals, 0.0))
    res = (vals >= med).to(vals.dtype)
    tl.store(out_ptr + i * N + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, median_dim=0):
        super(ModelNew, self).__init__()
        self.median_dim = median_dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        if self.median_dim == 0:
            _ge_median_dim0_kernel[(N,)](x, out, M, N, BLOCK=triton.next_power_of_2(M))
        else:
            _ge_median_dim1_kernel[(M,)](x, out, M, N, BLOCK=triton.next_power_of_2(N))
        return out
