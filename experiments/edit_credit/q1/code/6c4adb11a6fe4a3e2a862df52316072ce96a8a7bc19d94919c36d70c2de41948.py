import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_nansum_kernel(x_ptr, out_ptr, total, k, block_size: tl.constexpr):
    row = tl.program_id(0)
    base = row * total
    # Select top-k non-NaN values via repeated argmax on masked values.
    # Mask NaNs out by treating them as -inf.
    # Use a loop to find k largest values.
    vals = tl.zeros((k,), dtype=x_ptr.dtype.element_ty)
    # We need to find k largest. Use iterative selection.
    # For each of k iterations, find max of remaining elements.
    # Since total can be large, we process in tiles.
    # Simpler approach: load all elements into a buffer, then iteratively find max.
    # total = 128*128 = 16384, which fits in a block.
    # Load the entire row.
    cols = tl.arange(0, block_size)
    mask = cols < total
    x = tl.load(x_ptr + base + cols, mask=mask, other=float('-inf'))
    # Replace NaN with -inf
    x = tl.where(tl.isnan(x), float('-inf'), x)
    # Iteratively find top-k
    result = tl.zeros((k,), dtype=x_ptr.dtype.element_ty)
    for i in tl.range(0, k):
        mx = tl.max(x)
        result = tl.where(tl.arange(0, k) == i, mx, result)
        # Mask out the max element (set to -inf)
        x = tl.where(x == mx, float('-inf'), x)
    # Sum the top-k values (nansum - but we already replaced NaNs)
    total_sum = tl.sum(result)
    tl.store(out_ptr + row, total_sum)


class ModelNew(nn.Module):
    def __init__(self, input_size, k):
        super(ModelNew, self).__init__()
        self.k = k

    def forward(self, x):
        batch_size = x.shape[0]
        total = x.shape[1] * x.shape[2]
        out = torch.empty(batch_size, dtype=x.dtype, device=x.device)
        block_size = 1
        while block_size < total:
            block_size *= 2
        _topk_nansum_kernel[(batch_size,)](
            x, out, total, self.k, block_size=block_size
        )
        return out
