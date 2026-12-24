import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_hardsigmoid_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # hardtanh: clamp to [-1, 1]
    x = tl.maximum(tl.minimum(x, 1.0), -1.0)
    # hardsigmoid: clamp to [0, 1]
    x = tl.maximum(tl.minimum(x, 1.0), 0.0)
    tl.store(Y + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _hardtanh_hardsigmoid_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
