import torch
import triton
import triton.language as tl


@triton.jit
def _acos_maximum_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # Compute acos(x) via Newton refinement of asin.
    # Start with a polynomial approximation of asin(x), then refine with
    # Newton's method on f(y) = sin(y) - x:  y_{n+1} = y_n - (sin(y_n)-x)/cos(y_n)
    # Polynomial approx of asin(x) on [0,1] (degree 11, error < 1e-7):
    x2 = x * x
    # asin(x) = x * (1 + (1/3)x^2 * (1 + (3/5)x^2 * (1 + (5/7)x^2 * (1 + (7/9)x^2 * (1 + (9/11)x^2))))))
    # Using Horner form for stability:
    t = x2
    poly = 1.0
    poly = poly + t * (1.0 / 3.0)
    poly = poly + t * (1.0 / 3.0) * (3.0 / 5.0)
    # Use direct Horner: asin(x) = x * sum_{k=0}^{N} c_k * x^{2k}
    # c_k = (2k)! / (4^k (k!)^2 (2k+1))
    # For x in [0,1], the series converges but slowly near x=1.
    # Instead, use the identity: for x in [0,1],
    #   asin(x) = 2 * asin(x / (sqrt(2) + sqrt(2 - 2*x)))
    # (double-angle: asin(x) = 2*asin(x/(sqrt(2)+sqrt(2-2x))) for x in [0,1])
    # This maps x in [0,1] to argument in [0, 1/sqrt(2)], where the series converges fast.
    one = tl.full([BLOCK_SIZE], 1.0, dtype=tl.float32)
    two = tl.full([BLOCK_SIZE], 2.0, dtype=tl.float32)
    denom = tl.sqrt(two) + tl.sqrt(two - two * x)
    u = x / denom
    u2 = u * u
    # asin(u) series, u in [0, 0.7071], converges very fast
    s = (1.0
         + (1.0 / 3.0) * u2
         + (3.0 / 40.0) * u2 * u2
         + (5.0 / 112.0) * u2 * u2 * u2
         + (35.0 / 1152.0) * u2 * u2 * u2 * u2
         + (63.0 / 2816.0) * u2 * u2 * u2 * u2 * u2
         + (231.0 / 13312.0) * u2 * u2 * u2 * u2 * u2 * u2
         + (143.0 / 10240.0) * u2 * u2 * u2 * u2 * u2 * u2 * u2)
    asin_u = u * s
    asin_x = 2.0 * asin_u
    y = 1.5707963267948966 - asin_x
    # One Newton refinement step on sin(y) = x
    sy = tl.sin(y)
    cy = tl.cos(y)
    y = y - (sy - x) / cy
    y = tl.maximum(y, tl.zeros([BLOCK_SIZE], dtype=tl.float32))
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_maximum_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
