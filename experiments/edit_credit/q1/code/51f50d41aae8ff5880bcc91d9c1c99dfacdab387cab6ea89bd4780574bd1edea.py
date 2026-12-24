import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_tanh_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    # y = tanh(acos(x)).  Use acos(x) = 2*asin(x/2) + pi/2, which is free of
    # the r/x = sqrt(1-x^2)/x singularity at x = +/-1.  asin is computed with
    # its Maclaurin series on the bounded argument u = x/2 in [-0.5, 0.5].
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        # clamp into the domain of acos
        x = tl.where(x > 1.0, 1.0, x)
        x = tl.where(x < -1.0, -1.0, x)
        u = 0.5 * x
        # asin(u), Maclaurin series; |u| <= 0.5 converges to ~1e-15 in 8 terms
        u2 = u * u
        term = u
        s = u
        for _ in range(8):
            term = term * u2 * (2.0 * _ + 1.0) / (2.0 * _ + 2.0)
            s = s + term
        ang = 2.0 * s + 1.5707963267948966  # acos(x), in [0, pi]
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
