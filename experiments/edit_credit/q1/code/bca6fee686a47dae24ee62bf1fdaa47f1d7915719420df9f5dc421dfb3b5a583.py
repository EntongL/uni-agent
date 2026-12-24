import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _prelu_tril_bias_kernel(X, W, B, OUT,
                            nC, nH, nW, total,
                            BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    a = tl.load(W)

    for idx in range(pid, total, nprog):
        w = idx % nW
        rem = idx // nW
        h = rem % nH
        rem2 = rem // nH
        c = rem2 % nC
        b = rem2 // nC
        ptr = X + b * nC * nH * nW + c * nH * nW + h * nW + w
        x = tl.load(ptr)
        prelu = tl.where(x > 0, x, x * a)
        val = tl.where(h >= w, prelu, 0.0)
        bv = tl.load(B + c)
        tl.store(ptr, val + bv)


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
        total = N * C * H * W
        grid = (256,)
        _prelu_tril_bias_kernel[grid](xp, a, bias, out, C, H, W, total,
                                      BLOCK=1)
        return out
