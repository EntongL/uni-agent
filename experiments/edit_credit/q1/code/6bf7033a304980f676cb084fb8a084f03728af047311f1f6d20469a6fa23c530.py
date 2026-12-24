import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_deg2rad_kernel2(XP, YP, OP,
                         S0, S1, S2,
                         XO0, XO1, XO2, XO3,
                         YO2, YO3,
                         NOUT,
                         DEGRAD,
                         BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < NOUT

    # offs row-major over (D0, S0, S1, S2); D0 = NOUT // (S0*S1*S2)
    rem = offs
    d3 = rem % S2
    rem1 = rem // S2
    d2 = rem1 % S1
    rem2 = rem1 // S1
    d1 = rem2 % S0
    d0 = rem2 // S0

    x_off = d0 * XO0 + d1 * XO1 + d2 * XO2 + d3 * XO3
    y_off = d2 * YO2 + d3 * YO3

    xval = tl.load(XP + x_off, mask=mask)
    yval = tl.load(YP + y_off, mask=mask)
    res = (xval * yval) * DEGRAD
    tl.store(OP + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(x)

        shape = x.shape
        D0, S0, S1, S2 = shape[0], shape[1], shape[2], shape[3]

        xs = x.stride()
        xo0, xo1, xo2, xo3 = xs[0], xs[1], xs[2], xs[3]
        ys = y.stride()
        yo2, yo3 = ys[2], ys[3]

        NOUT = x.numel()
        DEGRAD = 0.017453292519943295  # pi/180

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(NOUT, BLOCK_SIZE),)

        _mul_deg2rad_kernel2[(grid,)](
            x, y, out,
            S0, S1, S2,
            xo0, xo1, xo2, xo3,
            yo2, yo3,
            NOUT,
            DEGRAD,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
