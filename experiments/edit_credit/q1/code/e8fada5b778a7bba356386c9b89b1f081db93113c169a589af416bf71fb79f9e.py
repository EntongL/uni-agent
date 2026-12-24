import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_log_softmax_kernel(X, Y, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=float("-inf")).to(tl.float32)
    x = tl.minimum(tl.maximum(x, 0.0), 1.0)
    m = tl.max(x, 0)
    e = tl.exp(x - m, out_dtype=tl.float32)
    denom = tl.sum(e, 0)
    y = e / denom
    y = tl.log(y, out_dtype=tl.float32)
    tl.store(Y + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x2 = x.view(x.size(0), -1)
        M = x2.size(0)
        N = x2.size(1)
        out = torch.empty_like(x2, dtype=torch.float32)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _clamp_log_softmax_kernel[(M,)](x2, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
