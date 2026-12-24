import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(X, B, Y,
                     M, N,
                     BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    x_ptr = X + row * N
    b_ptr = B
    y_ptr = Y + row

    # reduce torch.any(x, dim=1) -> bool per row via max of (x != 0)
    acc = tl.zeros((), dtype=tl.int32)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        mask = cols < N
        vals = tl.load(x_ptr + cols, mask=mask, other=0.0)
        acc = tl.maximum(acc, tl.max((vals != 0.0).to(tl.int32), axis=0))

    any_val = tl.where(acc != 0, 1.0, 0.0)

    b = tl.load(b_ptr)
    v = any_val + b

    # GELU tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    C = 0.7978845608028654  # sqrt(2/pi)
    K = 0.044715
    z = C * (v + K * v * v * v)
    e = tl.exp(2.0 * z)
    tanh_z = (e - 1.0) / (e + 1.0)
    out = 0.5 * v * (1.0 + tanh_z)

    tl.store(y_ptr, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((M, self.bias.shape[0]), dtype=x.dtype, device=x.device)
        grid = (M,)
        _any_gelu_kernel[grid](x, self.bias, out, M, N, BLOCK_N=1024)
        return out
