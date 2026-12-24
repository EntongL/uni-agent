import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_lt_kernel(x_ptr, out_ptr, num_features, threshold):
    row = tl.program_id(0)
    base = row * num_features
    cols = tl.arange(0, 64)
    mask = cols < num_features
    vals = tl.load(x_ptr + base + cols, mask=mask, other=threshold)
    # all_lt is true iff the max of (vals >= threshold) is 0
    # equivalently: count of vals >= threshold is 0
    ge_count = tl.sum(tl.where(vals >= threshold, 1, 0), axis=0)
    result = ge_count == 0
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, num_features, threshold):
        super().__init__()
        self.num_features = num_features
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        out = torch.empty((batch_size, 1), dtype=torch.bool, device=x.device)
        _all_lt_kernel[(batch_size,)](x, out, self.num_features, self.threshold)
        return out
