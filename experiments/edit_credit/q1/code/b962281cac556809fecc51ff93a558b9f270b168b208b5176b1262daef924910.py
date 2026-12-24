import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _tril_bias_kernel(P, B, OUT,
                      nC, nH, nW, total,
                      BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    for idx in range(pid, total, nprog):
        w = idx % nW
        rem = idx // nW
        h = rem % nH
        rem2 = rem // nH
        c = rem2 % nC
        b = rem2 // nC
        ptr = P + b * nC * nH * nW + c * nH * nW + h * nW + w
        p = tl.load(ptr)
        val = tl.where(h >= w, p, 0.0)
        bv = tl.load(B + c)
        tl.store(ptr, val + bv)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, in_channels, bias_shape):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        N, C, H, W = x.shape
        x = x.contiguous()
        # PReLU (scalar weight broadcast over the tensor)
        w = self.prelu.weight.to(x.dtype)
        p = torch.where(x > 0, x, x * w)
        p = p.contiguous()
        bias = self.bias.reshape(C).to(x.dtype)
        out = p.clone()
        total = N * C * H * W
        grid = (256,)
        _tril_bias_kernel[grid](p, bias, out, C, H, W, total, BLOCK=1)
        return out
