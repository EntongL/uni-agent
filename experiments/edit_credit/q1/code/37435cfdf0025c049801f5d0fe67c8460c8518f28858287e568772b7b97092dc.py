import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_kernel(x_ptr, out_ptr, idx_ptr, N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, N)
    vals = tl.load(x_ptr + row * N + cols)
    vals = tl.math.erf(vals)
    # sort ascending via repeated argmin (stable enough for distinct floats)
    sorted_vals = tl.zeros([N], dtype=vals.dtype)
    sorted_idx = tl.zeros([N], dtype=tl.int32)
    remaining = tl.ones([N], dtype=tl.int32)
    for i in tl.range(0, N):
        masked = tl.where(remaining == 1, vals, float('inf'))
        min_val = tl.min(masked)
        # index of first occurrence of min_val among remaining
        is_min = (masked == min_val) & (remaining == 1)
        # pick lowest index: use cumsum to find first
        first_idx = tl.min(tl.where(is_min, cols, N))
        sorted_vals = tl.where(cols == i, min_val, sorted_vals)
        sorted_idx = tl.where(cols == i, first_idx, sorted_idx)
        remaining = tl.where(cols == first_idx, 0, remaining)
    tl.store(out_ptr + row * N + cols, sorted_vals)
    tl.store(idx_ptr + row * N + cols, sorted_idx)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        idx = torch.empty(x.shape, dtype=torch.int32, device=x.device)
        N = x.shape[1]
        grid = (x.shape[0],)
        _erf_sort_kernel[grid](x, out, idx, N)
        return out, idx
