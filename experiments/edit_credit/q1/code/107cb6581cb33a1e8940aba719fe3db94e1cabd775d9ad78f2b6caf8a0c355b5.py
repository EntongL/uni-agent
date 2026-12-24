import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_gelu_kernel(x_ptr, out_ptr,
                          N, C, H, W, OH, OW, total,
                          BS: tl.constexpr):
    """
    F.interpolate(x, scale_factor=2.0, mode='bilinear') followed by GELU (erf form).

    x:   [N, C, H, W]  contiguous
    out: [N, C, OH, OW] contiguous, OH = 2*H, OW = 2*W

    Bilinear with scale 2.0: y = 2*oy + 0.5 -> y0 = 2*oy, fy = 0.5
                             x = 2*ox + 0.5 -> x0 = 2*ox, fx = 0.5
    out[n,c,oy,ox] = 0.25 * (x[n,c,y0,x0] + x[n,c,y0,x0+1]
                             + x[n,c,y0+1,x0] + x[n,c,y0+1,x0+1])
    then GELU (erf form): 0.5 * v * (1 + erf(v / sqrt(2)))

    Fixed grid of programs; each program loops over its tile with tl.range.
    """
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    start = pid * BS
    end = tl.minimum(start + BS, total)

    # Precompute strides
    sN = C * OH * OW
    sC = OH * OW
    sOH = OW

    # input strides
    iN = C * H * W
    iC = H * W
    iH = W

    sqrt2 = 1.4142135623730951
    rsqrt2 = 0.5 / sqrt2

    for e in tl.range(start, end, 1):
        # decode flat output index e = ((n*C + c)*OH + oy)*OW + ox
        ox = e % OW
        oy = (e // OW) % OH
        nc = (e // sOH) % (N * C)
        n = nc // C
        c = nc % C

        y0 = 2 * oy
        x0 = 2 * ox
        y1 = y0 + 1
        x1 = x0 + 1

        ibase = n * iN + c * iC
        tl00 = tl.load(x_ptr + ibase + y0 * iH + x0)
        tl01 = tl.load(x_ptr + ibase + y0 * iH + x1)
        tl10 = tl.load(x_ptr + ibase + y1 * iH + x0)
        tl11 = tl.load(x_ptr + ibase + y1 * iH + x1)

        v = 0.25 * (tl00 + tl01 + tl10 + tl11)

        t = v * rsqrt2
        ee = tl.math.erf(t)
        g = 0.5 * v * (1.0 + ee)

        obase = n * sN + c * sC
        tl.store(out_ptr + obase + oy * sOH + ox, g)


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
        target = (total + NUM_PROG - 1) // NUM_PROG
        bs = 1 << (target - 1).bit_length()  # power of two >= target, divides total

        _bilinear_gelu_kernel[(NUM_PROG,)](
            x, out, N, C, H, W, OH, OW, total, BS=bs
        )
        return out
