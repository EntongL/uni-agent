import torch
import triton
import triton.language as tl


@triton.jit
def _median_kernel(x_ptr, out_ptr, M, N, median_dim, BLOCK: tl.constexpr):
    # Compute median along median_dim.
    # x shape: (M, N). median_dim 0 -> along M (N outputs), median_dim 1 -> along N (M outputs).
    if median_dim == 0:
        # For each column j, gather x[:, j] and find median.
        j = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        vals = tl.load(x_ptr + offs * N + j, mask=offs < M, other=float('inf'))
        # sort via simple selection: use tl.sort if available
        sorted_vals = tl.sort(vals)
        # median: for even count average of two middle, for odd the middle
        # torch.median for even returns lower middle element
        mid = (M - 1) // 2
        med = tl.load(x_ptr + 0)  # placeholder
        # extract element at index mid from sorted_vals
        idx = tl.arange(0, BLOCK)
        med = tl.sum(tl.where(idx == mid, sorted_vals, 0.0))
        tl.store(out_ptr + j, med)
    else:
        # For each row i, gather x[i, :] and find median.
        i = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        vals = tl.load(x_ptr + i * N + offs, mask=offs < N, other=float('inf'))
        sorted_vals = tl.sort(vals)
        mid = (N - 1) // 2
        idx = tl.arange(0, BLOCK)
        med = tl.sum(tl.where(idx == mid, sorted_vals, 0.0))
        tl.store(out_ptr + i, med)


@triton.jit
def _ge_kernel(x_ptr, med_ptr, out_ptr, M, N, median_dim, BLOCK: tl.constexpr):
    # out = x >= median
    pid = tl.program_id(0)
    if median_dim == 0:
        # med has N entries; each element (i,j) compares to med[j]
        row = pid
        offs = tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
        m = tl.load(med_ptr + offs, mask=mask, other=0.0)
        res = (x >= m).to(x.dtype)
        tl.store(out_ptr + row * N + offs, res, mask=mask)
    else:
        # med has M entries; each element (i,j) compares to med[i]
        row = pid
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
        BLOCK = max(M, N)
        BLOCK = triton.next_power_of_2(BLOCK)
        if self.median_dim == 0:
            grid = (N,)
        else:
            grid = (M,)
        _median_kernel[grid](x, med, M, N, self.median_dim, BLOCK=BLOCK)
        out = torch.empty_like(x)
        _ge_kernel[(M,)](x, med, out, M, N, self.median_dim, BLOCK=triton.next_power_of_2(N))
        return out
