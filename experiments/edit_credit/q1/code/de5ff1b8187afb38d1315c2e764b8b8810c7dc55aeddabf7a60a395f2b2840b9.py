import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_softmax_kernel(x_ptr, out_ptr, in_features):
    row = tl.program_id(0)
    cols = tl.arange(0, 128)
    mask = cols < in_features
    x = tl.load(x_ptr + row * in_features + cols, mask=mask, other=0.0)
    isnan = tl.math.isnan(x)
    y = tl.where(isnan, 1.0, 0.0).to(tl.float32)
    # softmax over the row: y is 0/1, exp(y) = 1 or e
    exp_y = tl.exp(y)
    denom = tl.sum(exp_y, axis=0)
    result = exp_y / denom
    tl.store(out_ptr + row * in_features + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x, dtype=torch.float32)
        grid = (x.shape[0],)
        _isnan_softmax_kernel[grid](x, out, self.in_features)
        return out
