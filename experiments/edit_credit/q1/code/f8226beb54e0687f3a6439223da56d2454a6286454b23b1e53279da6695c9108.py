import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _atan2_kernel(x, y):
    # atan2(x, y) -> angle in [-pi, pi]
    PI: tl.constexpr = 3.14159265358979323846
    HALF_PI: tl.constexpr = 1.57079632679489661923
    abs_x = tl.abs(x)
    abs_y = tl.abs(y)
    ratio = tl.where(abs_y >= abs_x, x / y, y / x)
    t = tl.atan(ratio)
    q1 = tl.where(y > 0, t, PI - t)
    q2 = tl.where(y <= 0, t - PI, -PI - t)
    return tl.where(x >= 0, q1, q2)


@triton.jit
def _acos_tanh_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for offset in range(pid * BLOCK_SIZE, n_elements, num_progs * BLOCK_SIZE):
        block = offset + tl.arange(0, BLOCK_SIZE)
        mask = block < n_elements
        x = tl.load(x_ptr + block, mask=mask)
        # acos(x) = pi/2 - atan2(x, sqrt(1 - x^2))
        denom = tl.sqrt(1.0 - x * x)
        a = 1.57079632679489661923 - _atan2_kernel(x, denom)
        t = tl.math.tanh(a)
        tl.store(out_ptr + block, t, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (256,)
        _acos_tanh_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
