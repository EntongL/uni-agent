import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_kernel(x):
    # Compute acos(x) for x in [-1, 1] using Newton's method.
    # For x >= 0 use acos directly (small angles, cos' = -sin != 0 at start).
    # For x < 0 use acos(x) = pi/2 - asin(x), solving sin(y) = x for y in [-pi/2,0].
    pi = 3.14159265358979323846
    pos = x >= 0.0
    # branch A: acos, solve cos(y) = x, init y = 0.5
    # branch B: asin, solve sin(y) = x, init y = x
    y = tl.where(pos, 0.5, x)
    for _ in tl.static_range(14):
        s = tl.sin(y)
        c = tl.cos(y)
        # A: f = c - x, fp = -s -> y -= (c-x)/(-s)
        # B: f = s - x, fp = c  -> y -= (s-x)/c
        step_a = (c - x) / (-s)
        step_b = (s - x) / c
        y = y - tl.where(pos, step_a, step_b)
    # A: result = y ; B: result = pi/2 - y
    return tl.where(pos, y, 0.5 * pi - y)


@triton.jit
def _acos_log_softmax_kernel(
    x_ptr, out_ptr,
    num_features,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < num_features
    x = tl.load(x_ptr + row * num_features + offs, mask=mask, other=0.0)
    a = _acos_kernel(x)
    m = tl.max(a, axis=0)
    e = tl.exp(a - m)
    lse = tl.log(tl.sum(e, axis=0))
    out = a - m - lse
    tl.store(out_ptr + row * num_features + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        batch_size, num_features = x.shape
        BLOCK_N = triton.next_power_of_2(num_features)
        _acos_log_softmax_kernel[(batch_size,)](
            x, out,
            num_features,
            BLOCK_N=BLOCK_N,
        )
        return out
