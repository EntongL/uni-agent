import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_softmax_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=0.0)
    is_nan = tl.isnan(x)
    vals = tl.where(is_nan, 1.0, 0.0).to(tl.float32)
    # mask out-of-bounds to 0 so they don't affect sum/exp
    vals = tl.where(mask, vals, 0.0)
    total = tl.sum(vals, axis=0)
    out = vals / total
    tl.store(Out + row * N + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.shape[1]
        block_n = triton.next_power_of_2(n)
        grid = (x.shape[0],)
        _isnan_softmax_kernel[grid](x, out, n, BLOCK_N=block_n)
        return out
