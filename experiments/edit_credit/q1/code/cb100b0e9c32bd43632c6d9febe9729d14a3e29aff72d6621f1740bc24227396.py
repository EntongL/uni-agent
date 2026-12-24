import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_softmax_kernel(x_ptr, out_ptr, in_features, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < in_features
    x = tl.load(x_ptr + row * in_features + cols, mask=mask, other=0.0)
    isnan_mask = tl.math.isnan(x)
    # softmax over boolean (0/1) values; NaN positions become 1
    vals = tl.where(isnan_mask, 1.0, 0.0)
    # mask out-of-bounds to -inf so they don't contribute
    vals = tl.where(mask, vals, float('-inf'))
    exp_vals = tl.exp(vals - tl.max(vals, axis=0))
    result = exp_vals / tl.sum(exp_vals, axis=0)
    tl.store(out_ptr + row * in_features + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty_like(x, dtype=torch.float32)
        BLOCK_N = 64
        _isnan_softmax_kernel[(x.shape[0],)](
            x, out, self.in_features, BLOCK_N=BLOCK_N
        )
        return out
