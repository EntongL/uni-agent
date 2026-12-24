import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(X, Out, HALF, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < HALF
    x_base = X + row * (2 * HALF)
    a = tl.load(x_base + offs, mask=mask)
    b = tl.load(x_base + HALF + offs, mask=mask)
    sig = 1.0 / (1.0 + tl.exp(-a))
    res = sig * b
    tl.store(Out + row * HALF + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_shape = bias_shape
        self.half = in_features // 2

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], self.half, device=x.device, dtype=x.dtype)
        HALF = self.half
        BLOCK_SIZE = triton.next_power_of_2(HALF)
        _glu_kernel[(x.shape[0],)](x, out, HALF, BLOCK_SIZE=BLOCK_SIZE)
        return out
