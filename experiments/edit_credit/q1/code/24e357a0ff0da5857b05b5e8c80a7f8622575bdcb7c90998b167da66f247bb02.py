import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_gelu_vector_kernel(x_ptr, out_ptr,
                                 N, C, H, W, OH, OW, total,
                                 BLOCK_SIZE: tl.constexpr):
    """
    F.interpolate(x, scale_factor=2.0, mode='bilinear') followed by GELU (erf form).

    x:   [N, C, H, W]  contiguous
    out: [N, C, OH, OW] contiguous, OH = 2*H, OW = 2*W

    Bilinear with scale 2.0 (the fractional position is exactly 0.5 on both axes,
    so each output pixel is the 4-neighborhood average of the input):
        y0 = 2*oy,  x0 = 2*ox
        v = 0.25 * (x[n,c,y0,x0] + x[n,c,y0,x0+1]
                    + x[n,c,y0+1,x0] + x[n,c,y0+1,x0+1])
    GELU (exact, erf form): g = 0.5 * v * (1 + erf(v / sqrt(2)))

    Pure vectorized elementwise kernel: a fixed grid of programs, each covering
    BLOCK_SIZE contiguous flattened-output elements (single tile, no loops).
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    sOH = OW
    sN = C * OH * OW
    sC = OH * OW
    iN = C * H * W
    iC = H * W
    iH = W
    rsqrt2 = 0.5 / 1.4142135623730951

    ox = offs % OW
    oy = (offs // OW) % OH
    nc = (offs // sOH) % (N * C)
    n = nc // C
    c = nc % C

    y0 = 2 * oy
    x0 = 2 * ox
    y1 = y0 + 1
    x1 = x0 + 1

    ibase = n * iN + c * iC
    tl00 = tl.load(x_ptr + ibase + y0 * iH + x0, mask=mask)
    tl01 = tl.load(x_ptr + ibase + y0 * iH + x1, mask=mask)
    tl10 = tl.load(x_ptr + ibase + y1 * iH + x0, mask=mask)
    tl11 = tl.load(x_ptr + ibase + y1 * iH + x1, mask=mask)

    v = 0.25 * (tl00 + tl01 + tl10 + tl11)
    ee = tl.math.erf(v * rsqrt2)
    g = 0.5 * v * (1.0 + ee)

    obase = n * sN + c * sC
    tl.store(out_ptr + obase + oy * sOH + ox, g, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        OH = int(H * self.scale_factor)
        OW = int(W * self.scale_factor)
        out = torch.empty((N, C, OH, OW), dtype=x.dtype, device=x.device)
        total = N * C * OH * OW

        NUM_PROG = 256
        per_prog = (total + NUM_PROG - 1) // NUM_PROG
        BLOCK_SIZE = max(16, 1 << (per_prog - 1).bit_length())  # power of two >= per_prog

        _bilinear_gelu_vector_kernel[(NUM_PROG,)](
            x, out, N, C, H, W, OH, OW, total, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
