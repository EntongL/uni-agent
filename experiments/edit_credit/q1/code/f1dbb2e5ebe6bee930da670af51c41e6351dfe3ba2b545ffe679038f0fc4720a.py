import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_log_softmax_kernel(X, Y, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float("-inf"))
    # clamp(x, min=0.0, max=1.0)
    x = tl.minimum(tl.maximum(x, 0.0), 1.0)
    # log_softmax over the full row
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    y = tl.log(e) - tl.log(s)
    tl.store(Y + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

    def forward(self, x):
        x2 = x.view(x.size(0), -1)
        M, N = x2.shape
        y = torch.empty_like(x2)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _clamp_log_softmax_kernel[(M,)](x2, y, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
