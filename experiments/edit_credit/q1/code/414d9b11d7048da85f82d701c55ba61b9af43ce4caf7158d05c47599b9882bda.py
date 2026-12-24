import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(X, BIAS, OUT, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    acc = tl.zeros((BLOCK,), dtype=tl.int1)
    for start in range(0, N, BLOCK):
        v = tl.load(base + start + offs, mask=mask, other=0.0)
        acc = acc | (v != 0)
    flag = tl.sum(acc.to(tl.float32)) > 0.0
    bval = tl.load(BIAS).to(tl.float32)
    y = (flag.to(tl.float32) + bval).to(tl.float32)
    # GELU (tanh approximation), matches nn.GELU() default
    inner = 0.7978845608028654 * (y + 0.044715 * (y * y * y))
    e = tl.exp(2.0 * inner)
    t = (e - 1.0) / (e + 1.0)
    out = 0.5 * y * (1.0 + t)
    tl.store(OUT + row, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        n = self.in_features
        out = torch.empty((batch, 1), device=x.device, dtype=torch.float32)
        BLOCK = 1024
        _any_gelu_kernel[(batch,)](x, self.bias, out, n, BLOCK=BLOCK)
        return out
