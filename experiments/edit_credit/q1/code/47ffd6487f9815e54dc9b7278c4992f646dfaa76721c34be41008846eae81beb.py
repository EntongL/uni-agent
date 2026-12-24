import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_lt_kernel(x_ptr, out_ptr, num_features, threshold, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * num_features
    idx = tl.arange(0, BLOCK_SIZE)
    mask = idx < num_features
    vals = tl.load(base + idx, mask=mask, other=float('inf'))
    result = tl.max(vals) < threshold
    tl.store(out_ptr + row, result.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_features, threshold):
        super().__init__()
        self.num_features = num_features
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty(x.shape[0], 1, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(self.num_features)
        _all_lt_kernel[(x.shape[0],)](x, out, self.num_features, self.threshold, BLOCK_SIZE=BLOCK_SIZE)
        return out
