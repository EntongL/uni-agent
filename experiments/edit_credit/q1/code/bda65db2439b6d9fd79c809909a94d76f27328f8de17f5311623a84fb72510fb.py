import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_kernel(x_ptr, out_ptr, idx_ptr, N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, N)
    vals = tl.load(x_ptr + row * N + cols)
    vals = tl.erf(vals)
    # stable ascending sort via repeated argmin (N is small, 128)
    # use a simple selection sort in a loop
    result = vals
    indices = cols
    for i in tl.range(0, N):
        # find min of result[i:]
        mask = cols >= i
        masked = tl.where(mask, result, float('inf'))
        min_val = tl.min(masked)
        min_idx = tl.min(tl.where(masked == min_val, cols, N))
        # place min_val at position i
        result = tl.where(cols == i, min_val, result)
        indices = tl.where(cols == i, min_idx, indices)
        # remove the picked element so it is not picked again
        result = tl.where(cols == min_idx, float('inf'), result)
    tl.store(out_ptr + row * N + cols, result)
    tl.store(idx_ptr + row * N + cols, indices)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        idx = torch.empty(x.shape, dtype=torch.int32, device=x.device)
        N = x.shape[1]
        grid = (x.shape[0],)
        _erf_sort_kernel[grid](x, out, idx, N=N)
        return out, idx
