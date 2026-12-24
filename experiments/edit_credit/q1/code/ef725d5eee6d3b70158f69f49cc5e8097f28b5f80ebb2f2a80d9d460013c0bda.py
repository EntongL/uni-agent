import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_kernel(x_ptr, out_ptr, idx_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    vals = tl.erf(vals)
    # sort ascending with indices via repeated argmin
    result = tl.zeros((BLOCK,), dtype=vals.dtype)
    indices = tl.zeros((BLOCK,), dtype=tl.int32)
    remaining = tl.full((BLOCK,), 1, dtype=tl.int32)
    for i in range(0, N):
        # find min among remaining
        masked_vals = tl.where(remaining == 1, vals, float('inf'))
        min_val = tl.min(masked_vals)
        # index of first occurrence of min_val among remaining
        is_min = (masked_vals == min_val) & (remaining == 1)
        # first index where is_min is true
        min_idx = tl.min(tl.where(is_min, offs, BLOCK))
        result = tl.where(offs == i, min_val, result)
        indices = tl.where(offs == i, min_idx, indices)
        remaining = tl.where(offs == min_idx, 0, remaining)
    tl.store(out_ptr + base + offs, result, mask=mask)
    tl.store(idx_ptr + base + offs, indices, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        out = torch.empty_like(x)
        indices = torch.empty((rows, cols), dtype=torch.int32, device=x.device)
        BLOCK = 128
        grid = (rows,)
        _erf_sort_kernel[grid](x, out, indices, cols, BLOCK=BLOCK)
        return out, indices
