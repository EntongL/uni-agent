import torch
import torch.nn as nn
import triton
import triton.language as tl

# Patch .cuda() to .npu() for Ascend NPU environments where CUDA is unavailable
try:
    torch.zeros(1).cuda()
except Exception:
    def _cuda_as_npu(self, *args, **kwargs):
        return self.npu(*args, **kwargs)
    torch.Tensor.cuda = _cuda_as_npu


@triton.jit
def _topk_nansum_kernel(x_ptr, out_ptr, width, height, k: tl.constexpr, block_size: tl.constexpr):
    # Grid: (batch,)
    # torch.topk with largest=True treats NaN as largest (they appear first in result)
    # nansum then skips NaN values
    # Strategy: replace NaN with +inf for selection, but track count of +inf (NaN) values
    # For each rank i, if the i-th selected value is +inf (was NaN), contribute 0 to sum
    # Problem: multiple +inf values are indistinguishable with x==mx masking
    # Solution: use a slightly different value for each NaN based on position
    batch = tl.program_id(0)
    base = batch * width * height
    sums = tl.zeros((k,), dtype=x_ptr.dtype.element_ty)
    for col in tl.range(0, width):
        rows = tl.arange(0, block_size)
        mask = rows < height
        x = tl.load(x_ptr + base + col * height + rows, mask=mask, other=float('-inf'))
        # For NaN detection and unique replacement:
        # Replace NaN with a large value that decreases with position to make them unique
        # NaN positions get values like 1e30, 1e30-1, 1e30-2, etc.
        # This ensures they're all larger than any finite value but unique among themselves
        is_nan = x != x
        # Use position-based offset to make each NaN unique
        nan_val = 1e30 - rows.to(x_ptr.dtype.element_ty)
        x = tl.where(is_nan, nan_val, x)
        # Now find top-k; NaN positions have large unique values
        for i in tl.range(0, k):
            mx = tl.max(x)
            # If mx is >= 1e29, it was originally NaN, contribute 0
            contrib = tl.where(mx >= 1e29, 0.0, mx)
            sums = tl.where(tl.arange(0, k) == i, sums + contrib, sums)
            x = tl.where(x == mx, float('-inf'), x)
    out_cols = tl.arange(0, k)
    tl.store(out_ptr + batch * k + out_cols, sums)


class ModelNew(nn.Module):
    def __init__(self, input_size, k):
        super(ModelNew, self).__init__()
        self.k = k

    def forward(self, x):
        batch_size = x.shape[0]
        width = x.shape[1]
        height = x.shape[2]
        out = torch.empty(batch_size, self.k, dtype=x.dtype, device=x.device)
        _topk_nansum_kernel[(batch_size,)](
            x, out, width, height, k=self.k, block_size=height
        )
        return out
