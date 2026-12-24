import torch
import triton
import triton.language as tl


@triton.jit
def _sin_cos(t):
    # High-accuracy sin/cos via range reduction to [-pi/4, pi/4] + Taylor.
    # Returns (sin, cos) of t.
    inv_pi2 = 0.6366197723675814  # 2/pi
    q = tl.math.floor(t * inv_pi2 + 0.5)
    r = t - q * 1.5707963267948966
    r2 = r * r
    sin_r = r * (1.0 + r2 * (-1.0 / 6.0 + r2 * (1.0 / 120.0 + r2 * (-1.0 / 5040.0 + r2 * (1.0 / 362880.0)))))
    cos_r = 1.0 + r2 * (-0.5 + r2 * (1.0 / 24.0 + r2 * (-1.0 / 720.0 + r2 * (1.0 / 40320.0))))
    q0 = tl.math.floor(q)
    m = q0 - 4.0 * tl.math.floor(q0 / 4.0)
    s0 = tl.where(m == 0.0, sin_r, tl.where(m == 1.0, cos_r, tl.where(m == 2.0, -sin_r, -cos_r)))
    c0 = tl.where(m == 0.0, cos_r, tl.where(m == 1.0, -sin_r, tl.where(m == 2.0, -cos_r, sin_r)))
    return s0, c0


@triton.jit
def _acos_log2_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # Compute acos(x) by inverting our accurate cos via Newton's method.
    x2 = x * x
    t = 1.5707963267948966 - x - (x * x2) / 6.0 - (3.0 * x * x2 * x2) / 40.0 - (15.0 * x * x2 * x2 * x2) / 336.0
    for _ in tl.range(0, 6):
        s, c = _sin_cos(t)
        s = tl.where(tl.abs(s) < 1e-12, 1e-12, s)
        t = t - (c - x) / (-s)
    result = tl.log2(t)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(N, BLOCK),)
        _acos_log2_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out
