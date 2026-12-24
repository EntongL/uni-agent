import torch
import triton
import triton.language as tl


@triton.jit
def _acos_remainder_kernel(x_ptr, out_ptr, n, input_size, BLOCK: tl.constexpr):
    # fixed grid of 256 programs; loop tiles with tl.num_programs(0)
    num_progs = tl.num_programs(0)
    for pid in range(0, num_progs):
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        # clamp to avoid divergence of the Taylor series at x = +/-1
        x = tl.minimum(tl.maximum(x, -0.999999), 0.999999)
        # acos(x) = pi/2 - asin(x); asin via Taylor series in x
        x2 = x * x
        term = x
        s = term
        for k in range(1, 20):
            kk = k
            term = term * x2 * (2 * kk - 1) / (2 * kk)
            s = s + term / (2 * kk + 1)
        a = 1.5707963267948966 - s
        # torch.remainder(a, d) = a - d * floor(a / d), d > 0
        q = tl.math.floor(a / input_size)
        r = a - input_size * q
        tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (256,)
        _acos_remainder_kernel[grid](
            x, out, n, self.input_size, BLOCK=BLOCK
        )
        return out
