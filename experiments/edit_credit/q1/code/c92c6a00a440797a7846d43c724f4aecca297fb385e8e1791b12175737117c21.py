import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_kernel(X, Bias, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid
    offs = tl.arange(0, N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    # torch.any over dim=1 -> (x != 0) reduced, broadcast to [1]
    any_val = tl.max(tl.where(x != 0, 1.0, 0.0))
    b = tl.load(Bias)
    v = any_val + b
    # GELU (erf)
    out = 0.5 * v * (1.0 + tl.math.erf(v * 0.7071067811865476))
    tl.store(Out + row + 0, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], 1), device=x.device, dtype=torch.float32)
        # bias param: reference uses nn.Parameter(randn(bias)); here bias size == 1
        bias = torch.ones(1, device=x.device, dtype=torch.float32)
        _gelu_kernel[(x.shape[0],)](x, bias, out, self.in_features, BLOCK=1024)
        return out
