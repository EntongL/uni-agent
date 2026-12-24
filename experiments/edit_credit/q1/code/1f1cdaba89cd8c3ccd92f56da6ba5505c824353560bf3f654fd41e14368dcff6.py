import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_relu_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # Each program handles one row of the 2D input.
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=0.0)
    y = tl.maximum(x, 0.0)  # relu(x)
    # F.kl_div(input=x, target=y) = y * log(y / x) - y + x
    y_safe = tl.where(y > 0.0, y, 1.0)
    x_safe = tl.where(x > 0.0, x, 1.0)
    val = y * tl.log(y_safe / x_safe) - y + x
    val = tl.where(mask, val, 0.0)
    tl.store(out_ptr + row * N + offs, val, mask=mask)


@triton.jit
def _mean_bias_kernel(vals_ptr, bias_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # Each program handles one output element (column).
    col = tl.program_id(0)
    base = vals_ptr + col
    acc = tl.zeros((), dtype=tl.float32)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < N
        v = tl.load(base + offs * N, mask=m, other=0.0)
        acc += tl.sum(v)
    b = tl.load(bias_ptr + col)
    out = acc / N + b
    tl.store(out_ptr + col, out)


class ModelNew(nn.Module):
    def __init__(self, reduction_ratio, in_features, bias_shape):
        super().__init__()
        self.reduction_ratio = reduction_ratio
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        N = x.shape[0]
        M = x.shape[1]
        vals = torch.empty_like(x)
        _kl_relu_kernel[(N,)](x, vals, M, BLOCK=triton.next_power_of_2(M))
        out = torch.empty(M, device=x.device, dtype=x.dtype)
        _mean_bias_kernel[(M,)](vals, self.bias, out, N, BLOCK=256)
        return out
