import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_kernel(X, Bias, Out, N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, N)
    x = tl.load(X + row * N + offs)
    # torch.any over dim=1 -> (x != 0) reduced to scalar, broadcast to [1]
    any_val = tl.max(tl.where(x != 0, 1.0, 0.0))
    b = tl.load(Bias)
    v = any_val + b
    out = 0.5 * v * (1.0 + tl.math.erf(v * 0.7071067811865476))
    tl.store(Out + row, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], 1), device=x.device, dtype=torch.float32)
        _gelu_kernel[(x.shape[0],)](x, self.bias, out, N=self.in_features)
        return out
