import torch
import triton
import triton.language as tl


@triton.jit
def _atan_approx(t):
    # atan(t) for t in [0, 1/sqrt(2)] via Taylor series
    # atan(t) = t - t^3/3 + t^5/5 - t^7/7 + t^9/9 - t^11/11 + t^13/13 - t^15/15
    t2 = t * t
    # Horner form: t * (1 + t2*(-1/3 + t2*(1/5 + t2*(-1/7 + t2*(1/9 + t2*(-1/11 + t2*(1/13 + t2*(-1/15)))))))
    result = t * (1.0 + t2 * (-1.0 / 3.0 + t2 * (1.0 / 5.0 + t2 * (-1.0 / 7.0 + t2 * (1.0 / 9.0 + t2 * (-1.0 / 11.0 + t2 * (1.0 / 13.0 + t2 * (-1.0 / 15.0))))))))
    return result


@triton.jit
def _atan2_approx(y, x):
    # Compute atan2(y, x) using reduction to [0, pi/4] then Taylor
    # atan2(y,x) = 2 * atan(t) where t = y / (x + sqrt(x^2 + y^2)) when x >= 0
    # For x < 0, we need to add/subtract pi
    r = tl.sqrt(x * x + y * y)
    # Handle r == 0
    safe_r = tl.where(r == 0, 1.0, r)
    # t = y / (x + r), this is in [-1/sqrt(2), 1/sqrt(2)]
    denom = x + r
    safe_denom = tl.where(denom == 0, 1.0, denom)
    t = y / safe_denom
    # atan(t) for t in [-0.7071, 0.7071]
    at = _atan_approx(t)
    theta = 2.0 * at
    # If x < 0, add pi (if y >= 0) or subtract pi (if y < 0)
    pi = 3.141592653589793
    theta = tl.where(x < 0, theta + tl.where(y >= 0, pi, -pi), theta)
    # Handle r == 0: atan2(0,0) = 0
    theta = tl.where(r == 0, 0.0, theta)
    return theta


@triton.jit
def _sub_polar_kernel(a_ptr, b_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    e = offs
    batch = e // 64
    rest = e % 64
    base = batch * 128 + rest
    a0 = tl.load(a_ptr + base, mask=mask, other=0.0)
    b0 = tl.load(b_ptr + base, mask=mask, other=0.0)
    a1 = tl.load(a_ptr + base + 64, mask=mask, other=0.0)
    b1 = tl.load(b_ptr + base + 64, mask=mask, other=0.0)
    x = a0 - b0
    y = a1 - b1
    r = tl.sqrt(x * x + y * y)
    theta = _atan2_approx(y, x)
    tl.store(out_ptr + base, r, mask=mask)
    tl.store(out_ptr + base + 64, theta, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(a)
        N = a.shape[0] * a.shape[2] * a.shape[3]  # 32*8*8 = 2048
        BLOCK = 256
        grid = (N // BLOCK,)
        _sub_polar_kernel[grid](a, b, out, N, BLOCK=BLOCK)
        return out
