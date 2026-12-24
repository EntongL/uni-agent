import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _prelu_tril_bias_kernel(X, W, B, OUT,
                            nC, nH, nW,
                            BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (nC * nH * nW)
    rem = pid % (nC * nH * nW)
    c = rem // (nH * nW)
    rem2 = rem % (nH * nW)
    h = rem2 // nW
    w = rem2 % nW

    xptr = X + b * nC * nH * nW + c * nH * nW + h * nW + w
    bptr = B + c

    x = tl.load(xptr)
    a = tl.load(W)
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
        a = self.prelu.weight.reshape(1).to(x.dtype)
        bias = self.bias.reshape(C).to(x.dtype)
        out = xp.clone()
        grid = (N * C * H * W,)
        _prelu_tril_bias_kernel[grid](xp, a, bias, out, C, H, W,
                                      BLOCK_H=1, BLOCK_W=W)
        return out
