import torch
import triton
import triton.language as tl


@triton.jit
def _atan_newton(x, iterations: tl.constexpr):
    # atan via Newton iteration: y_{n+1} = y_n + (x - y_n) / (1 + y_n^2)
    # Converges quadratically for |x| <= 1.
    y = x
    for _ in tl.range(0, iterations):
        y = y + (x - y) / (1.0 + y * y)
    return y


@triton.jit
def _acos_clamp_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # acos(x) = 2 * atan(sqrt(1-x^2) / sqrt(1+x^2))
    one = 1.0
    t = tl.sqrt((one - x * x) / (one + x * x))
    y = 2.0 * _atan_newton(t, 10)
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
