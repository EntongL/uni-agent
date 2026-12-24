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
def _topk_nansum_kernel(x_ptr, out_ptr, total, k: tl.constexpr, block_size: tl.constexpr):
    row = tl.program_id(0)
    base = row * total
    cols = tl.arange(0, block_size)
    mask = cols < total
    x = tl.load(x_ptr + base + cols, mask=mask, other=float('-inf'))
    # Replace NaN with -inf: NaN is the only value where x != x
    x = tl.where(x != x, float('-inf'), x)
    # Iteratively find top-k largest values
    result = tl.zeros((k,), dtype=x_ptr.dtype.element_ty)
    for i in tl.range(0, k):
        mx = tl.max(x)
        result = tl.where(tl.arange(0, k) == i, mx, result)
        x = tl.where(x == mx, float('-inf'), x)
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
        _topk_nansum_kernel[(batch_size,)](
            x, out, total, k=self.k, block_size=total
        )
        return out
