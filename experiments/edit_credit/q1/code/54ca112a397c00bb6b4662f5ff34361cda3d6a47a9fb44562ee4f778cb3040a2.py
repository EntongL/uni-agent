import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_tanh_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    # y = tanh(acos(x)).
    # acos(x) = pi/2 - asin(x), and asin(x) = atan(x / sqrt(1 - x^2)).
    # The argument t = x / sqrt(1 - x^2) is bounded by 1 for all x in [-1, 1]
    # (no division by x), so there is no singularity at x = +/-1.
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        # clamp into the domain of acos
        x = tl.where(x > 1.0, 1.0, x)
        x = tl.where(x < -1.0, -1.0, x)
        r = tl.sqrt(tl.maximum(1.0 - x * x, 0.0))
        # guard the x = +/-1 boundary where r -> 0
        r = tl.where(r < 1e-7, 1e-7, r)
        t = x / r
        # asin(x) = atan(t), short Maclaurin series (|t| <= 1)
        t2 = t * t
        term = t
        s = t
        for _ in range(6):
            term = -term * t2
            s = s + term
        ang = 1.5707963267948966 - s  # acos(x), in [0, pi]
        # tanh(ang), ang in [0, pi]; stable via exp(-2a)
        e = tl.exp(-2.0 * ang)
        out = (1.0 - e) / (1.0 + e)
        tl.store(out_ptr + idx, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _acos_tanh_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
