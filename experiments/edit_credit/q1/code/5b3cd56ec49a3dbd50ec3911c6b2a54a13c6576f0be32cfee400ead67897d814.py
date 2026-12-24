import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_log_softmax_kernel(
    X_ptr,
    Y_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    base = row * N
    x = tl.load(X_ptr + base + offs, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, 0.0), 1.0)

    m = tl.max(x, axis=0)
    x = x - m
    ex = tl.exp(x)
    denom = tl.sum(ex, axis=0)

    out = x - tl.log(denom)
    tl.store(Y_ptr + base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        B = x.size(0)
        N = x.numel() // B
        x2 = x.view(B, N)
        y = torch.empty_like(x2)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _clamp_log_softmax_kernel[(B,)](x2, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
