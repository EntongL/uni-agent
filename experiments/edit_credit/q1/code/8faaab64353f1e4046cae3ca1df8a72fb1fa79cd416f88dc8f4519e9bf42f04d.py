import torch
import triton
import triton.language as tl


@triton.jit
def _atan_taylor(t, N: tl.constexpr):
    # atan(t) via Taylor series for |t| <= 1:
    #   t - t^3/3 + t^5/5 - ...
    # term_k = (-1)^k t^(2k+1)/(2k+1)
    # term_k = term_{k-1} * (-t^2) * (2k-1)/(2k+1)
    t2 = t * t
    result = t
    term = t
    for k in tl.range(1, N):
        term = term * (-t2) * (2 * k - 1) / (2 * k + 1)
        result = result + term
    return result


@triton.jit
def _atan(t):
    # Range reduction: for t > 0.5, atan(t) = pi/4 + atan((t-1)/(t+1))
    # (t-1)/(t+1) in [-1/3, 0] when t in [0.5, 1] -> fast Taylor convergence.
    half = 0.5
    pi4 = 0.78539816339744830962
    big = tl.where(t > half, (t - 1.0) / (t + 1.0), t)
    return _atan_taylor(big, 12) + tl.where(t > half, pi4, 0.0)


@triton.jit
def _acos_clamp_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # acos(x) = 2 * atan(sqrt(1-x^2) / sqrt(1+x^2))
    one = 1.0
    t = tl.sqrt((one - x * x) / (one + x * x))
    y = 2.0 * _atan(t)
    y = tl.maximum(y, 0.0)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_clamp_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
