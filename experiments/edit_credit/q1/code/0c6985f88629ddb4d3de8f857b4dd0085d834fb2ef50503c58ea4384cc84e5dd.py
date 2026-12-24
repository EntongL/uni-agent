import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_softmax_kernel(X, OUT, in_features: tl.constexpr):
    # Each program handles one row (batch element)
    row_idx = tl.program_id(0)
    cols = tl.arange(0, in_features)
    x = tl.load(X + row_idx * in_features + cols)
    # isnan -> float: 1.0 where NaN, 0.0 elsewhere
    mask_vals = tl.where(tl.isnan(x), 1.0, 0.0)
    # softmax along dim=1
    max_val = tl.max(mask_vals, axis=0)
    exp_vals = tl.exp(mask_vals - max_val)
    out = exp_vals / tl.sum(exp_vals, axis=0)
    tl.store(OUT + row_idx * in_features + cols, out)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty_like(x)
        batch_size = x.shape[0]
        grid = (batch_size,)
        _isnan_softmax_kernel[grid](x, out, self.in_features)
        return out
