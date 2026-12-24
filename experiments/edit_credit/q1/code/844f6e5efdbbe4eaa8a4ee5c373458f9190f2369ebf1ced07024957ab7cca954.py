import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_lt_kernel(x_ptr, out_ptr, threshold, num_features):
    row = tl.program_id(0)
    base = x_ptr + row * num_features
    cols = tl.arange(0, 64)
    mask = cols < num_features
    vals = tl.load(base + cols, mask=mask, other=threshold + 1)
    lt = (vals < threshold).to(tl.int32)
    # count how many are NOT less than threshold (within valid range)
    not_lt = tl.sum(tl.where(mask, 1 - lt, 0))
    result = not_lt == 0
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, num_features, threshold):
        super().__init__()
        self.num_features = num_features
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty((x.shape[0], 1), dtype=torch.bool, device=x.device)
        _all_lt_kernel[(x.shape[0],)](x, out, self.threshold, self.num_features)
        return out
