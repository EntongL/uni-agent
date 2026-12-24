import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_softmax_kernel(X, Out, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    x = tl.load(X + row * BLOCK_N + cols)
    is_nan = x != x
    vals = tl.where(is_nan, 1.0, 0.0).to(tl.float32)
    out = tl.exp(vals)
    tl.store(Out + row * BLOCK_N + cols, out)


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
        _isnan_softmax_kernel[grid](x, out, BLOCK_N=block_n)
        return out
