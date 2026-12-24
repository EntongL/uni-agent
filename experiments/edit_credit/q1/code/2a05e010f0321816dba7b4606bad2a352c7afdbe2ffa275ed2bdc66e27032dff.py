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
        # acos(x) = atan2(sqrt(1 - x^2), x); exact at x = +/-1
        one_minus_x2 = tl.maximum(1.0 - x * x, 0.0)
        a = tl.math.atan2(tl.sqrt(one_minus_x2), x)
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
