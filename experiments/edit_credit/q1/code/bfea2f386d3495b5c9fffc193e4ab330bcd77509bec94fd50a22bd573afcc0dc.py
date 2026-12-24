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
    # For each batch, for each column, find top-k from height elements
    # NaNs sort as +inf in topk (largest=True), then nansum skips them
    # So: find top-k (with NaNs as +inf), then sum only non-NaN values
    batch = tl.program_id(0)
    base = batch * width * height
    sums = tl.zeros((k,), dtype=x_ptr.dtype.element_ty)
    for col in tl.range(0, width):
        rows = tl.arange(0, block_size)
        mask = rows < height
        x = tl.load(x_ptr + base + col * height + rows, mask=mask, other=float('-inf'))
        # Replace NaN with +inf so they sort to the top (matching torch.topk behavior)
        x = tl.where(x != x, float('inf'), x)
        # Find top-k largest values
        for i in tl.range(0, k):
            mx = tl.max(x)
            # Only add to sum if not +inf (i.e., not originally NaN)
            sums = tl.where(tl.arange(0, k) == i, sums + tl.where(mx == float('inf'), 0.0, mx), sums)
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
