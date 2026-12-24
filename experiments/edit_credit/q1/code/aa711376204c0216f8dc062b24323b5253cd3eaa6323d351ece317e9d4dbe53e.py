import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _prelu_tril_bias_kernel(X, W, B, OUT,
                            nH, nW,
                            BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (nH * nW)
    rem = pid % (nH * nW)
    h = rem // nW
    w = rem % nW

    offs = tl.arange(0, BLOCK_W)
    xptr = X + b * nH * nW + h * nW + w
    wptr = W + w
    bptr = B + w

    x = tl.load(xptr)
    a = tl.load(wptr)
    prelu = tl.where(x > 0, x, x * a)
    keep = (h >= w)
    val = tl.where(keep, prelu, 0.0)
    bv = tl.load(bptr)
    tl.store(xptr, val + bv)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, in_channels, bias_shape):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        N, C, H, W = x.shape
        xp = x.contiguous()
        a = self.prelu.weight.reshape(1, 1, W).to(x.dtype)
        bias = self.bias.reshape(1, 1, W).to(x.dtype)
        out = xp.clone()
        grid = (N * C * H * W,)
        _prelu_tril_bias_kernel[grid](xp, a, bias, out, H, W,
                                      BLOCK_H=1, BLOCK_W=W)
        return out
