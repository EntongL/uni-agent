import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_lt_kernel(X, Out, threshold, num_features, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < num_features
    x = tl.load(X + row * num_features + offs, mask=mask, other=1.0)
    cond = tl.where(mask, x < threshold, 1)
    result = tl.min(cond)
    tl.store(Out + row, result)


class ModelNew(nn.Module):
    def __init__(self, num_features, threshold):
        super().__init__()
        self.num_features = num_features
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty((x.shape[0], 1), device=x.device, dtype=torch.bool)
        BLOCK = 32
        _all_lt_kernel[(x.shape[0],)](x, out, self.threshold, self.num_features, BLOCK=BLOCK)
        return out
