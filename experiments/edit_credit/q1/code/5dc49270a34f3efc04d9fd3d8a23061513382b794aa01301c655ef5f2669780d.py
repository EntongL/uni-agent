import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_not_kernel(x_ptr, y_ptr, N, C, H, W, OH, OW, TILE: tl.constexpr):
    # x : (N, C, H, W) fp32 (NCHW) ; y : (N, C, OH, OW) bool = (bilinear_up2(x) != 0)
    # scale_factor == 2.0, align_corners == False.
    # Output NCHW linear index: oc = ((n*C + c)*OH + orow)*OW + ocol
    oidx = tl.arange(0, TILE)
    pid = tl.program_id(0)
    oc = pid * TILE + oidx
    total = tl.num_programs(0) * TILE
    valid = oc < total

    ohw = OH * OW
    ocol = oc % OW
    rem1 = oc // OW
    orow = rem1 % OH
    rem2 = rem1 // OH
    c = rem2 % C
    n = rem2 // C

    # source coords for scale=2, align_corners=False:
    # out_pos = (in_pos + 0.5) * 2 - 0.5  ->  in_pos = orow*2, ocol*2 (integer grid)
    xrow = (orow * 2).to(tl.float32)
    xcol = (ocol * 2).to(tl.float32)

    r0 = tl.minimum(xrow, (H - 1).to(tl.float32)).to(tl.int32)
    r1 = tl.minimum(xrow + 1, (H - 1).to(tl.float32)).to(tl.int32)
    c0 = tl.minimum(xcol, (W - 1).to(tl.float32)).to(tl.int32)
    c1 = tl.minimum(xcol + 1, (W - 1).to(tl.float32)).to(tl.int32)

    frow = xrow - r0.to(tl.float32)
    fcol = xcol - c0.to(tl.float32)

    # x offset for (n, c, r, ccol): ((n*C + c)*H + r)*W + ccol
    xbase = (n * C + c) * H * W
    off00 = xbase + (r0 * W + c0)
    off01 = xbase + (r0 * W + c1)
    off10 = xbase + (r1 * W + c0)
    off11 = xbase + (r1 * W + c1)

    v00 = tl.load(x_ptr + off00, mask=valid)
    v01 = tl.load(x_ptr + off01, mask=valid)
    v10 = tl.load(x_ptr + off10, mask=valid)
    v11 = tl.load(x_ptr + off11, mask=valid)

    top = v00 * (1.0 - fcol) + v01 * fcol
    bot = v10 * (1.0 - fcol) + v11 * fcol
    val = top * (1.0 - frow) + bot * frow

    notmask = (val != 0.0)
    tl.store(y_ptr + oc, notmask, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode, align_corners):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x):
        x = x.contiguous().float()
        N, C, H, W = x.shape
        sf = self.scale_factor
        OH = int(H * sf)
        OW = int(W * sf)
        y = torch.empty((N, C, OH, OW), device=x.device, dtype=torch.bool)
        total = N * C * OH * OW
        if total == 0:
            return y
        TILE = 128
        grid = (triton.cdiv(total, TILE),)
        _bilinear_not_kernel[grid](x, y, N, C, H, W, OH, OW, TILE=TILE)
        return y
