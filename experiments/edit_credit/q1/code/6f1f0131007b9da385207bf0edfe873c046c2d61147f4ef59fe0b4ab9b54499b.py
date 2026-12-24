import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_lt_kernel(x_ptr, out_ptr, num_features, threshold):
    row = tl.program_id(0)
    cols = tl.arange(0, 64)
    mask = cols < num_features
    vals = tl.load(x_ptr + row * num_features + cols, mask=mask, other=threshold + 1.0)
    result = tl.all(tl.where(mask, vals < threshold, True))
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, num_features, threshold):
        super().__init__()
        self.num_features = num_features
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], 1), dtype=torch.bool, device=x.device)
        grid = (x.shape[0],)
        _all_lt_kernel[grid](x, out, self.num_features, self.threshold)
        return out
