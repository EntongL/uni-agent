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
    # Grid: (batch * width,)
    # Each program handles one (batch, col) pair
    # Finds top-k from height elements, stores the k values
    # Then a second kernel sums over width
    pid = tl.program_id(0)
    batch = pid // width
    col = pid % width
    base = batch * width * height + col * height
    rows = tl.arange(0, block_size)
    mask = rows < height
    x = tl.load(x_ptr + base + rows, mask=mask, other=float('-inf'))
    # Replace NaN with -inf (exclude from topk)
    x = tl.where(x != x, float('-inf'), x)
    # Find top-k and store
    out_cols = tl.arange(0, k)
    for i in tl.range(0, k):
        mx = tl.max(x)
        # If mx is -inf (no more valid values), store 0
        val = tl.where(mx == float('-inf'), 0.0, mx)
        tl.store(out_ptr + pid * k + i, val)
        x = tl.where(x == mx, float('-inf'), x)


@triton.jit
def _sum_over_width_kernel(topk_ptr, out_ptr, width, k: tl.constexpr):
    # Grid: (batch,)
    # Sum topk values over width dimension
    # topk_ptr shape: (batch * width, k)
    # out_ptr shape: (batch, k)
    batch = tl.program_id(0)
    out_cols = tl.arange(0, k)
    s = tl.zeros((k,), dtype=topk_ptr.dtype.element_ty)
    for col in tl.range(0, width):
        vals = tl.load(topk_ptr + (batch * width + col) * k + out_cols)
        s += vals
    tl.store(out_ptr + batch * k + out_cols, s)


class ModelNew(nn.Module):
    def __init__(self, input_size, k):
        super(ModelNew, self).__init__()
        self.k = k

    def forward(self, x):
        batch_size = x.shape[0]
        width = x.shape[1]
        height = x.shape[2]
        topk_buf = torch.empty(batch_size * width, self.k, dtype=x.dtype, device=x.device)
        out = torch.empty(batch_size, self.k, dtype=x.dtype, device=x.device)
        _topk_nansum_kernel[(batch_size * width,)](
            x, topk_buf, width, height, k=self.k, block_size=height
        )
        _sum_over_width_kernel[(batch_size,)](
            topk_buf, out, width, k=self.k
        )
        return out
