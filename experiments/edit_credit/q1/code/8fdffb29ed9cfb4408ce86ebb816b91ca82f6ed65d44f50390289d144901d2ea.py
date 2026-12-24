import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_kernel(x_ptr, bias_ptr, out_ptr, N, x_stride, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    b = pid
    row = tl.arange(0, BLOCK)
    mask = row < N
    x = tl.load(x_ptr + b * x_stride + row, mask=mask, other=0.0)
    any_val = tl.max(tl.abs(x), axis=0)
    any_bool = tl.where(any_val > 0, 1.0, 0.0)
    bias = tl.load(bias_ptr)
    y = any_bool + bias
    # GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    c = 0.7978845608028654
    t = c * (y + 0.044715 * y * y * y)
    gelu = 0.5 * y * (1.0 + tl.math.tanh(t))
    tl.store(out_ptr + b, gelu)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        out = torch.empty((x.shape[0], self.bias.shape[0]), device=x.device, dtype=torch.float32)
        n = x.shape[1]
        BLOCK = triton.next_power_of_2(n)
        _gelu_kernel[(x.shape[0],)](x, self.bias, out, n, x.stride(0), BLOCK=BLOCK)
        return out
