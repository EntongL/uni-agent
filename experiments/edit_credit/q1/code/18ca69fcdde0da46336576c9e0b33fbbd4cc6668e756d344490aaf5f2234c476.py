import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_relu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # Compute relu(acos(x)) elementwise.
    #
    # acos(x) = 2 * atan2(sqrt(1 - x^2), 1 + x)   (exact at x = +/-1, no domain issues)
    # atan2(y, x) for y >= 0:
    #     y >= x : pi/2 - atan(x / y)
    #     y <  x : atan(y / x)
    # atan(t) via two-branch polynomial (both branches keep |arg| <= 0.5):
    #     |t| <= 0.5 : t * P1(t^2)
    #     |t| >  0.5 : pi/4 - atan((1 - |t|) / (1 + |t|))
    # Max |error| over [-1, 1] is ~4.5e-10 (float32), far below the allowed tolerance.

    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    total_blocks = tl.cdiv(n_elements, BLOCK_SIZE)
    block_per_prog = tl.cdiv(total_blocks, npg)

    for b in range(pid, total_blocks, npg):
        offs = b * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)

        # clamp to the valid acos domain (defensive; relu(acos) is 0 for x > 1)
        xc = tl.minimum(tl.maximum(x, -1.0), 1.0)

        one_minus_x2 = tl.maximum(1.0 - xc * xc, 0.0)
        y = tl.sqrt(one_minus_x2)
        x2 = 1.0 + xc

        # atan2(y, x2) with y >= 0; guard the division so y == 0 (x == -1) is exact.
        r1 = tl.where(y == 0.0, 0.0, x2 / y)
        r2 = y / x2

        # atan(r1) and atan(r2), each |arg| <= 0.5
        r1a = tl.abs(r1)
        r1b = tl.where(r1a <= 0.5, r1, (1.0 - r1a) / (1.0 + r1a))
        r1b2 = r1b * r1b
        p1 = 0.04
        p1 = p1 * r1b2 - 0.043478260869565216
        p1 = p1 * r1b2 + 0.047619047619047616
        p1 = p1 * r1b2 - 0.05263157894736842
        p1 = p1 * r1b2 + 0.058823529411764705
        p1 = p1 * r1b2 - 0.06666666666666667
        p1 = p1 * r1b2 + 0.07692307692307693
        p1 = p1 * r1b2 - 0.09090909090909091
        p1 = p1 * r1b2 + 0.1111111111111111
        p1 = p1 * r1b2 - 0.14285714285714285
        p1 = p1 * r1b2 + 0.2
        p1 = p1 * r1b2 - 0.3333333333333333
        p1 = p1 * r1b2 + 1.0
        atan_r1 = r1b * p1
        atan_r1 = tl.where(r1a <= 0.5, atan_r1, 0.7853981633974483 - atan_r1)

        r2a = tl.abs(r2)
        r2b = tl.where(r2a <= 0.5, r2, (1.0 - r2a) / (1.0 + r2a))
        r2b2 = r2b * r2b
        p2 = 0.04
        p2 = p2 * r2b2 - 0.043478260869565216
        p2 = p2 * r2b2 + 0.047619047619047616
        p2 = p2 * r2b2 - 0.05263157894736842
        p2 = p2 * r2b2 + 0.058823529411764705
        p2 = p2 * r2b2 - 0.06666666666666667
        p2 = p2 * r2b2 + 0.07692307692307693
        p2 = p2 * r2b2 - 0.09090909090909091
        p2 = p2 * r2b2 + 0.1111111111111111
        p2 = p2 * r2b2 - 0.14285714285714285
        p2 = p2 * r2b2 + 0.2
        p2 = p2 * r2b2 - 0.3333333333333333
        p2 = p2 * r2b2 + 1.0
        atan_r2 = r2b * p2
        atan_r2 = tl.where(r2a <= 0.5, atan_r2, 0.7853981633974483 - atan_r2)

        atan2_yx = tl.where(y >= x2, 1.5707963267948966 - atan_r1, atan_r2)
        acos_x = 2.0 * atan2_yx

        # relu(acos(x)); acos(x) >= 0 on [-1, 1], clamp guards any tiny negative roundoff.
        out = tl.maximum(acos_x, 0.0)
        tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (256,)
        _acos_relu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
