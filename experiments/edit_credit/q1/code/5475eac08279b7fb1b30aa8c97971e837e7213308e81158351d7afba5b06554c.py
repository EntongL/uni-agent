import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(x_ptr, bias_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    any_val = tl.max(tl.where(vals != 0, 1.0, 0.0), axis=0)
    b = tl.load(bias_ptr)
    y = any_val + b
    # exact GELU: x * Phi(x) with Phi via erf
    c = 0.7071067811865476
    phi = 0.5 * (1.0 + tl.erf(y * c))
    y = y * phi
    tl.store(out_ptr + row, y)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        N = self.in_features
        out = torch.empty((B, 1), device=x.device, dtype=torch.float32)
        BLOCK = triton.next_power_of_2(N)
        _any_gelu_kernel[(B,)](x, self.bias, out, N, BLOCK=BLOCK)
        return out
