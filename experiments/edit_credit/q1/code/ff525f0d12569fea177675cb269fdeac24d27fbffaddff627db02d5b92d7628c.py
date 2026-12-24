import torch
import triton
import triton.language as tl


@triton.jit
def _acos_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)

    # expm1(x) = exp(x) - 1
    e = tl.exp(x)
    t = e - 1.0

    # acos(t) = 2 * atan2(sqrt(1 - t^2), 1 + t)
    one_minus_t2 = 1.0 - t * t
    one_minus_t2 = tl.maximum(one_minus_t2, 0.0)
    s = tl.sqrt(one_minus_t2)
    y = 1.0 + t

    # atan2(s, y) via Cody-Waite reduction
    r = s / y
    r = tl.where(y < 0.0, -r, r)
    r = tl.where(y == 0.0, 1.0, r)
    r = tl.where(y < 0.0, -1.0, r)

    # polynomial for atan(r) on [-1, 1]
    r2 = r * r
    p = r * (1.0 + r2 * (-1.0 / 3.0 + r2 * (1.0 / 5.0 + r2 * (-1.0 / 7.0 + r2 * (1.0 / 9.0 + r2 * (-1.0 / 11.0 + r2 * (1.0 / 13.0 + r2 * (-1.0 / 15.0 + r2 * (1.0 / 17.0)))))))))

    # atan2(s, y) = atan(r) + (pi/2) * sign(y)
    half_pi = 1.57079632679489661923
    sign_y = tl.where(y < 0.0, -1.0, 1.0)
    atan2_val = p + half_pi * sign_y

    res = 2.0 * atan2_val
    tl.store(Y + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _acos_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
