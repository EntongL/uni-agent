import torch
import triton
import triton.language as tl


@triton.jit
def _acos_maximum_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # Use the double-angle reduction: asin(x) = 2 * asin(x / (sqrt(2) + sqrt(2 - 2x)))
    # This maps x in [0,1] to u in [0, 1/sqrt(2)] ~ [0, 0.7071]
    # where the Taylor series for asin converges quickly.
    one = tl.full([BLOCK_SIZE], 1.0, dtype=tl.float32)
    two = tl.full([BLOCK_SIZE], 2.0, dtype=tl.float32)
    denom = tl.sqrt(two) + tl.sqrt(two - two * x)
    u = x / denom
    u2 = u * u
    # asin(u) = u * (c0 + c1*u2 + c2*u2^2 + ... + cN*u2^N)
    # c_k = (2k)! / (4^k (k!)^2 (2k+1))
    # c0=1, c1=1/3, c2=3/40, c3=5/112, c4=35/1152, c5=63/2816,
    # c6=231/13312, c7=143/10240, c8=795/66560, c9=5005/458752
    # Horner from highest degree:
    s = (1.0
         + u2 * (1.0 / 3.0)
         + u2 * u2 * (3.0 / 40.0)
         + u2 * u2 * u2 * (5.0 / 112.0)
         + u2 * u2 * u2 * u2 * (35.0 / 1152.0)
         + u2 * u2 * u2 * u2 * u2 * (63.0 / 2816.0)
         + u2 * u2 * u2 * u2 * u2 * u2 * (231.0 / 13312.0)
         + u2 * u2 * u2 * u2 * u2 * u2 * u2 * (143.0 / 10240.0)
         + u2 * u2 * u2 * u2 * u2 * u2 * u2 * u2 * (795.0 / 66560.0)
         + u2 * u2 * u2 * u2 * u2 * u2 * u2 * u2 * u2 * (5005.0 / 458752.0))
    asin_u = u * s
    asin_x = 2.0 * asin_u
    # acos(x) = pi/2 - asin(x)
    y = 1.5707963267948966 - asin_x
    # Newton refinement: solve sin(y) = x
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
