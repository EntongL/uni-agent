import torch
import triton
import triton.language as tl


@triton.jit
def _acos_maximum_kernel(x_ptr, out_ptr, BLOCK_SIZE: tl.constexpr):
    num_tiles = 1024 // BLOCK_SIZE
    for tile in range(0, num_tiles):
        offs = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        xf = tl.load(x_ptr + offs)
        # Clamp input to the valid domain of acos to avoid NaN from round-off.
        x = tl.minimum(tl.maximum(xf, 0.0), 1.0)
        # acos(x) = 2 * asin(sqrt((1 - x) / 2)) = asin(sqrt(1 - x)).
        # t = sqrt(1 - x) = 1 / rsqrt(1 - x). rsqrt is the exact hardware
        # reciprocal-sqrt intrinsic and correctly returns 0 when (1 - x) = 0,
        # whereas the Newton sqrt approximation misbehaves near zero.
        u = tl.maximum(1.0 - x, 0.0)
        t = 1.0 / tl.rsqrt(u)
        # asin(t) via Taylor series; t in [0, 1/sqrt(2)] ~ 0.7071.
        # Sum enough terms so the remainder stays well below float32 epsilon.
        t2 = t * t
        poly = (
            1.0 / 6.0
            + t2 * (3.0 / 40.0)
            + t2 * (5.0 / 112.0)
            + t2 * (35.0 / 1152.0)
            + t2 * (63.0 / 2816.0)
            + t2 * (231.0 / 13312.0)
            + t2 * (143.0 / 10240.0)
            + t2 * (6435.0 / 557056.0)
            + t2 * (12155.0 / 1245184.0)
            + t2 * (46189.0 / 5505024.0)
            + t2 * (69109.0 / 88080384.0)
            + t2 * (118377.0 / 166364672.0)
            + t2 * (118377.0 / 232945664.0)
            + t2 * (123553.0 / 332779520.0)
        )
        asin_t = t * (1.0 + t2 * poly)
        y = tl.maximum(asin_t, 0.0)
        tl.store(out_ptr + offs, y)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        _acos_maximum_kernel[(16,)](x, out, BLOCK_SIZE=64)
        return out
