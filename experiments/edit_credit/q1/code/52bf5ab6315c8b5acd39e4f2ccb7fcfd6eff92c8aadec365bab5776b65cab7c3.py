import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_linspace_kernel(
    X, OUT,
    R, C,          # row (H) and col (W) sizes
    NCH,           # R*C, number of (r,c) elements
    BH,            # batch * channels
    dR, dC,        # 2.0/(R-1), 2.0/(C-1)
    BLOCK_BH: tl.constexpr,
):
    pid = tl.program_id(0)
    nc = pid  # one (r,c) per program, scalar

    r = nc // C
    c = nc % C

    rx = -1.0 + dR * r.to(tl.float32)
    cx = -1.0 + dC * c.to(tl.float32)
    scale = rx * cx

    bch = tl.arange(0, BLOCK_BH)
    mask = bch < BH
    base = bch.to(tl.int64) * NCH + nc
    x = tl.load(X + base, mask=mask)
    tl.store(OUT + base, x * scale, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, grid_shape):
        super().__init__()
        self.grid_shape = grid_shape

    def forward(self, x):
        R = self.grid_shape[0]
        C = self.grid_shape[1]
        NCH = R * C
        shape = x.shape
        if shape[-2:] == (R, C):
            BH = x.numel() // NCH
        else:
            BH = x.numel()
            NCH = 1
            R = 1
            C = 1

        x2 = x.contiguous()
        out = torch.empty_like(x2)
        xflat = x2.view(-1)
        oflat = out.view(-1)

        dR = 2.0 / (R - 1) if R > 1 else 0.0
        dC = 2.0 / (C - 1) if C > 1 else 0.0

        BLOCK_BH = max(1, triton.next_power_of_2(BH))
        grid = (NCH,)
        _meshgrid_linspace_kernel[grid](
            xflat, oflat, R, C, NCH, BH, dR, dC, BLOCK_BH=BLOCK_BH,
        )
        return out.view(shape)
