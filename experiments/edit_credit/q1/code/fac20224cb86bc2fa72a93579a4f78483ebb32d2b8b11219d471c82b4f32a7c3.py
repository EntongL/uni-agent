import torch
import triton
import triton.language as tl


@triton.jit
def _atan_approx(t):
    # atan(t) for t in [-1/sqrt(2), 1/sqrt(2)] via Taylor series
    t2 = t * t
    result = t * (1.0 + t2 * (-1.0 / 3.0 + t2 * (1.0 / 5.0 + t2 * (-1.0 / 7.0 + t2 * (1.0 / 9.0 + t2 * (-1.0 / 11.0 + t2 * (1.0 / 13.0 + t2 * (-1.0 / 15.0))))))))
    return result


@triton.jit
def _atan2_approx(y, x):
    r = tl.sqrt(x * x + y * y)
    safe_r = tl.where(r == 0, 1.0, r)
    denom = x + r
    safe_denom = tl.where(denom == 0, 1.0, denom)
    t = y / safe_denom
    at = _atan_approx(t)
    theta = 2.0 * at
    pi = 3.141592653589793
    theta = tl.where(x < 0, theta + tl.where(y >= 0, pi, -pi), theta)
    theta = tl.where(r == 0, 0.0, theta)
    return theta


@triton.jit
def _sub_polar_kernel(a_ptr, b_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    # output is complex [32, 8, 8], N = 2048
    # a, b are [32, 2, 8, 8]
    # for output index i (in [0, 2048)): batch = i // 64, rest = i % 64
    batch = offs // 64
    rest = offs % 64
    base = batch * 128 + rest
    a0 = tl.load(a_ptr + base, mask=mask, other=0.0)
    b0 = tl.load(b_ptr + base, mask=mask, other=0.0)
    a1 = tl.load(a_ptr + base + 64, mask=mask, other=0.0)
    b1 = tl.load(b_ptr + base + 64, mask=mask, other=0.0)
    x = a0 - b0
    y = a1 - b1
    r = tl.sqrt(x * x + y * y)
    theta = _atan2_approx(y, x)
    # complex output: real = r * cos(theta) = x, imag = r * sin(theta) = y
    # Actually torch.polar(abs, angle) = abs * exp(i*angle) = abs*cos(angle) + i*abs*sin(angle)
    # abs*cos(angle) = r * (x/r) = x, abs*sin(angle) = r * (y/r) = y
    # So the complex result is simply x + i*y
    tl.store(out_ptr + offs * 2, x, mask=mask)
    tl.store(out_ptr + offs * 2 + 1, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # output: complex [32, 8, 8]
        out = torch.empty(a.shape[0], a.shape[2], a.shape[3], dtype=torch.complex64, device=a.device)
        N = a.shape[0] * a.shape[2] * a.shape[3]  # 2048
        BLOCK = 256
        grid = (N // BLOCK,)
        _sub_polar_kernel[grid](a, b, out, N, BLOCK=BLOCK)
        return out
