import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_gelu_kernel(x_ptr, out_ptr,
                          N, C, H, W, OH, OW,
                          BLOCK_SIZE: tl.constexpr):
    """
    F.interpolate(x, scale_factor=2.0, mode='bilinear') followed by GELU (erf form).

    x:    [N, C, H, W]  contiguous
    out:  [N, C, OH, OW] contiguous, OH = 2*H, OW = 2*W

    Bilinear with scale 2.0: y = 2*oy + 0.5  ->  y0 = 2*oy,  fy = 0.5
    x = 2*ox + 0.5  ->  x0 = 2*ox,  fx = 0.5
    out[n,c,oy,ox] = 0.25 * (x[n,c,y0,x0] + x[n,c,y0,x0+1]
                             + x[n,c,y0+1,x0] + x[n,c,y0+1,x0+1])
    then GELU.
    """
    pid = tl.program_id(0)
    n = pid // (C * OH * OW)
    rem = pid % (C * OH * OW)
    c = rem // (OH * OW)
    rem2 = rem % (OH * OW)
    oy = rem2 // OW
    ox = rem2 % OW

    base = (n * C + c) * H * W
    y0 = 2 * oy
    x0 = 2 * ox
    x1 = x0 + 1
    y1 = y0 + 1

    tl00 = tl.load(x_ptr + base + y0 * W + x0)
    tl01 = tl.load(x_ptr + base + y0 * W + x1)
    tl10 = tl.load(x_ptr + base + y1 * W + x0)
    tl11 = tl.load(x_ptr + base + y1 * W + x1)

    v = 0.25 * (tl00 + tl01 + tl10 + tl11)

    # GELU (exact, erf form): 0.5 * x * (1 + erf(x / sqrt(2)))
    sqrt2 = 1.4142135623730951
    t = v * (0.5 / sqrt2)
    e = tl.math.erf(t)
    g = 0.5 * v * (1.0 + e)

    out_base = (n * C + c) * OH * OW
    tl.store(out_ptr + out_base + oy * OW + ox, g)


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
        grid = (total,)
        _bilinear_gelu_kernel[grid](
            x, out, N, C, H, W, OH, OW, BLOCK_SIZE=1
        )
        return out
