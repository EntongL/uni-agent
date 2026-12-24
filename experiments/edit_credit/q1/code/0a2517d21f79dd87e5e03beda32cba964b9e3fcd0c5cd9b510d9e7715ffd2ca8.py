import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_rne_kernel(x_ptr, y_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    """Round-half-to-even (banker's rounding), matching torch.round.
    Flat 1D contiguous indexing. Fixed grid of 256 programs; each program
    loops its tiles with stride tl.num_programs(0)."""
    base = tl.program_id(0)
    stride = tl.num_programs(0)
    start = base * BLOCK_SIZE
    while start < n_elem:
        offs = start + tl.arange(0, BLOCK_SIZE)
        x = tl.load(x_ptr + offs)
        fl = x.to(tl.float32)
        f = tl.math.floor(fl)
        r = fl - f
        up = f + 1.0
        is_even = (f.to(tl.int32) & 1) == 0
        out = tl.where(r > 0.5, up,
                       tl.where(r < 0.5, f,
                                tl.where(is_even, f, up)))
        tl.store(y_ptr + offs, out.to(x.dtype))
        start += stride * BLOCK_SIZE


def _exact_pow2_divisor(n):
    if n <= 0:
        return 0
    if n & (n - 1) == 0:
        return n
    d = 1
    while (n % d) != 0 and d < 1024:
        d += 1
    return d if (n % d) == 0 else 0


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n = x.numel()
        if n > 0:
            bf = _exact_pow2_divisor(n)
            if bf == 0:
                return torch.round(x)
            x1 = x.view(-1)
            y1 = y.view(-1)
            nprog = n // bf
            if nprog <= 256:
                grid = (nprog,)
            else:
                grid = (256,)
            _round_rne_kernel[grid](x1, y1, n, BLOCK_SIZE=bf)
        return y
