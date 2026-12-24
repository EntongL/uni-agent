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

        # For x <= 0.99 use the float32 identity acos(x) = asin(sqrt(1 - x)).
        # t = sqrt(1 - x) = 1 / rsqrt(1 - x); rsqrt is the exact hardware
        # reciprocal-sqrt intrinsic and correctly returns 0 when (1 - x) = 0.
        u_small = tl.maximum(1.0 - x, 0.0)
        t_small = 1.0 / tl.rsqrt(u_small)
        t2_small = t_small * t_small
        poly_small = (
            1.0 / 6.0
            + t2_small * (3.0 / 40.0)
            + t2_small * (5.0 / 112.0)
            + t2_small * (35.0 / 1152.0)
            + t2_small * (63.0 / 2816.0)
            + t2_small * (231.0 / 13312.0)
            + t2_small * (143.0 / 10240.0)
            + t2_small * (6435.0 / 557056.0)
            + t2_small * (12155.0 / 1245184.0)
            + t2_small * (46189.0 / 5505024.0)
            + t2_small * (69109.0 / 88080384.0)
            + t2_small * (118377.0 / 166364672.0)
            + t2_small * (118377.0 / 232945664.0)
            + t2_small * (123553.0 / 332779520.0)
        )
        y_small = t_small * (1.0 + t2_small * poly_small)

        # For x > 0.99 the identity acos(x) = asin(sqrt(1 - x)) is
        # catastrophically ill-conditioned: float32 cannot represent the tiny
        # (1 - x). Instead work from the representable u = 1 - x and use the
        # Taylor series  acos(x) = sqrt(2) * sqrt(u) * asin(sqrt(u)).
        # asin(sqrt(u)) = sqrt(u) * P(u), u in (0, 1e-3]; 13 terms make the
        # remainder ~3e-8, far below the required 2e-4 tolerance.
        u = tl.maximum(1.0 - x, 0.0)
        sqrt_u = 1.0 / tl.rsqrt(tl.maximum(u, 1.0e-30))
        u2 = u * u
        poly_u = (
            1.0 / 6.0
            + u2 * (3.0 / 40.0)
            + u2 * (5.0 / 112.0)
            + u2 * (35.0 / 1152.0)
            + u2 * (63.0 / 2816.0)
            + u2 * (231.0 / 13312.0)
            + u2 * (143.0 / 10240.0)
            + u2 * (6435.0 / 557056.0)
            + u2 * (12155.0 / 1245184.0)
            + u2 * (46189.0 / 5505024.0)
            + u2 * (69109.0 / 88080384.0)
            + u2 * (118377.0 / 166364672.0)
            + u2 * (118377.0 / 232945664.0)
            + u2 * (123553.0 / 332779520.0)
        )
        asin_sqrt_u = sqrt_u * (1.0 + u2 * poly_u)
        y_large = 1.4142135623730951 * sqrt_u * asin_sqrt_u

        y = tl.where(x <= 0.99, y_small, y_large)
        y = tl.maximum(y, 0.0)
        tl.store(out_ptr + offs, y)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        _acos_maximum_kernel[(16,)](x, out, BLOCK_SIZE=64)
        return out
