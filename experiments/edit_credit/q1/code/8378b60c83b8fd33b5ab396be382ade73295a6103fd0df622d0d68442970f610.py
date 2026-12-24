import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_gelu_bias_kernel(X, B, OUT,
                           HW,
                           BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    for i in range(0, HW, BLOCK):
        flat = pid * HW + i + offs
        rmask = offs < HW
        x = tl.load(X + flat, mask=rmask, other=0.0)
        r = i + offs
        c = tl.where(rmask, offs, 0)
        keep = rmask & (c >= r)
        x = tl.where(keep, x, 0.0)
        c0: tl.constexpr = 0.7978845608028654
        c1: tl.constexpr = 0.044715
        t = c0 * (x + c1 * x * x * x)
        y = 0.5 * x * (1.0 + tl.tanh(t))
        b = tl.load(B + r, mask=rmask, other=0.0)
        y = y + b
        tl.store(OUT + flat, y, mask=rmask)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        orig = x.shape
        x = x.contiguous()
        flat = x.view(-1)
        B_, C, H, W = orig
        HW = H * W
        out = torch.empty_like(flat)
        BLOCK = 128
        b = self.bias.view(-1)
        _triu_gelu_bias_kernel[(C,)](flat, b, out, HW, BLOCK=BLOCK)
        return out.view(orig)
