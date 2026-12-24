import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(x_ptr, bias_ptr, out_ptr,
                     N,
                     BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + pid * N + offs, mask=mask, other=0.0)
    # torch.any over dim=1: true if any element is non-zero
    any_val = tl.max(tl.where(x != 0, 1.0, 0.0), axis=0)
    b = tl.load(bias_ptr)
    y = any_val + b
    # GELU tanh approximation
    y = 0.5 * y * (1.0 + tl.math.tanh(0.7978845608028654 * (y + 0.044715 * y * y * y)))
    tl.store(out_ptr + pid, y)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias))
        self.in_features = in_features

    def forward(self, x):
        B, N = x.shape
        out = torch.empty((B, self.bias.numel()), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(N)
        _any_gelu_kernel[(B,)](x, self.bias, out, N, BLOCK=BLOCK)
        return out
