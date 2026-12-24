import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_log_softmax_kernel(X, Y, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    x = tl.load(X + row * K + offs, mask=mask, other=float('-inf'))
    x = tl.maximum(x, 0.0)
    x = tl.minimum(x, 1.0)
    m = tl.max(x, 0)
    ex = tl.exp(x - m)
    s = tl.sum(ex, 0)
    p = ex * (1.0 / s)
    out = tl.log(p)
    tl.store(Y + row * K + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.K = in_features

    def forward(self, x):
        x = x.contiguous()
        B, K = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(K)
        _clamp_log_softmax_kernel[(B,)](x, y, K, BLOCK_SIZE=BLOCK_SIZE)
        return y
