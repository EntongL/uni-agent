import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_kernel(x_ptr, out_ptr, idx_ptr, N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, N)
    vals = tl.load(x_ptr + row * N + cols)
    vals = tl.erf(vals)
    # selection sort tracking positions
    work = vals
    positions = cols
    for i in tl.range(0, N):
        mask = cols >= i
        masked = tl.where(mask, work, float('inf'))
        min_val = tl.min(masked)
        min_pos = tl.min(tl.where(masked == min_val, cols, N))
        # value at position i is min_val; its original index is positions[min_pos]
        orig_idx = tl.min(tl.where(cols == min_pos, positions, N))
        out_i = tl.where(cols == i, min_val, 0.0)
        idx_i = tl.where(cols == i, orig_idx, 0)
        # accumulate into output via scatter
        # we will build final arrays by writing each i
        # store incrementally
        tl.store(out_ptr + row * N + i, min_val)
        tl.store(idx_ptr + row * N + i, orig_idx)
        # remove picked element from work
        work = tl.where(cols == min_pos, float('inf'), work)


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
