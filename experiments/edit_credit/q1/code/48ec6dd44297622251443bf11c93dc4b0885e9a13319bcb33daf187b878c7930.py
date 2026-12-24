import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_lt_kernel(x_ptr, out_ptr, num_features, threshold):
    row = tl.program_id(0)
    cols = tl.arange(0, 64)
    mask = cols < num_features
    vals = tl.load(x_ptr + row * num_features + cols, mask=mask, other=threshold)
    lt = (vals < threshold).to(tl.int32)
    total = tl.max(tl.where(mask, lt, 0), axis=0)
    count = tl.sum(tl.where(mask, 1, 0), axis=0)
    result = total == count
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, num_features, threshold):
        super().__init__()
        self.num_features = num_features
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty((x.shape[0], 1), device=x.device, dtype=torch.bool)
        _all_lt_kernel[(x.shape[0],)](x, out, self.num_features, self.threshold)
        return out
