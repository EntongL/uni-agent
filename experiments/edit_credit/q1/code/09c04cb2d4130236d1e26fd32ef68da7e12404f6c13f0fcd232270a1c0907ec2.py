import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_lt_kernel(X, Out, num_features, threshold, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    count_ge = tl.zeros([1], dtype=tl.float32)
    for i in range(0, num_features, BLOCK):
        cols = i + tl.arange(0, BLOCK)
        mask = cols < num_features
        vals = tl.load(X + row * num_features + cols, mask=mask, other=-1e30)
        count_ge += tl.sum((vals >= threshold).to(tl.float32))
    tl.store(Out + row, count_ge[0] == 0)


class ModelNew(nn.Module):
    def __init__(self, num_features, threshold):
        super().__init__()
        self.num_features = num_features
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty(x.shape[0], 1, dtype=torch.bool, device=x.device)
        _all_lt_kernel[(x.shape[0],)](x, out, self.num_features, self.threshold, BLOCK=self.num_features)
        return out
