import torch
import triton
import triton.language as tl


@triton.jit
def _topk_clip_kernel(x_ptr, out_vals_ptr, out_idx_ptr, N, K, min_val, max_val):
    row = tl.program_id(0)
    base = row * N
    # load the whole row
    cols = tl.arange(0, N)
    mask = cols < N
    vals = tl.load(x_ptr + base + cols, mask=mask, other=float('-inf'))
    # iterative top-k selection
    for k in tl.range(0, K):
        # find max value and its index
        m = tl.max(vals)
        # index of first occurrence of max
        idx = tl.sum(tl.where((vals == m) & mask, cols, 0))
        # store clipped value and index
        clipped = tl.minimum(tl.maximum(m, min_val), max_val)
        tl.store(out_vals_ptr + row * K + k, clipped)
        tl.store(out_idx_ptr + row * K + k, idx)
        # remove this element
        vals = tl.where(cols == idx, float('-inf'), vals)


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float, max_val: float):
        super(ModelNew, self).__init__()
        self.k = k
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: torch.Tensor):
        x = x.contiguous()
        rows, N = x.shape
        out_vals = torch.empty((rows, self.k), device=x.device, dtype=x.dtype)
        out_idx = torch.empty((rows, self.k), device=x.device, dtype=torch.int64)
        _topk_clip_kernel[(rows,)](
            x, out_vals, out_idx, N, self.k, self.min_val, self.max_val,
            num_warps=1,
        )
        return out_vals, out_idx
