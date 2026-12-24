import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_softmax_kernel(x_ptr, out_ptr, in_features, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < in_features
    x = tl.load(x_ptr + row * in_features + cols, mask=mask, other=0.0)
    isnan = tl.isnan(x)
    vals = tl.where(isnan, 1.0, 0.0)
    # softmax over the row (mask out-of-range as -inf so they contribute 0)
    vals = tl.where(mask, vals, float('-inf'))
    exp = tl.exp(vals - tl.max(vals, axis=0))
    out = exp / tl.sum(exp, axis=0)
    tl.store(out_ptr + row * in_features + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty_like(x, dtype=torch.float32)
        BLOCK = tl.next_power_of_2(self.in_features)
        _isnan_softmax_kernel[(x.shape[0],)](x, out, self.in_features, BLOCK=BLOCK)
        return out
