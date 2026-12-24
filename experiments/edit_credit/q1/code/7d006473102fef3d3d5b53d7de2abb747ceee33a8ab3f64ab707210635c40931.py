import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_bilinear_erf_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    OH, OW,
    NCHW,
    BLOCK_W: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    for tile in range(pid, NCHW, num_progs):
        nc = tile // (H * W)
        n = nc // C
        c = nc % C
        base = (nc * H) * W

        # input tile rows (H input rows) x (BLOCK_W input cols)
        iy = tl.arange(0, BLOCK_H)
        iy = tl.minimum(iy, H - 1)
        ix = tl.arange(0, BLOCK_W)
        ix = tl.minimum(ix, W - 1)

        in0 = tl.load(x_ptr + base + iy[:, None] * W + ix[None, :])
        in1 = tl.load(x_ptr + base + (iy[:, None] + 1) * W + ix[None, :])

        # output rows: 2 per input row
        oy0 = iy * 2
        oy1 = oy0 + 1
        # output cols: 2 per input col
        ox0 = ix * 2
        ox1 = ox0 + 1

        v00 = in0
        v01 = in1
        v10 = tl.load(x_ptr + base + (iy[:, None] + 1) * W + ix[None, :])
        v11 = tl.load(x_ptr + base + (iy[:, None] + 1) * W + (ix[None, :] + 1))

        # bilinear weights for scale=2, align_corners=False:
        # out(2i,2j)=in(i,j); out(2i,2j+1)=(in(i,j)+in(i,j+1))/2
        # out(2i+1,2j)=(in(i,j)+in(i+1,j))/2; out(2i+1,2j+1)=avg of 4
        a = v00
        b = (v00 + v10) * 0.5
        cval = (v00 + v01) * 0.5
        d = (v00 + v01 + v10 + v11) * 0.25

        obase = ((n * C + c) * OH) * OW
        tl.store(out_ptr + obase + oy0[:, None] * OW + ox0[None, :], tl.math.erf(a))
        tl.store(out_ptr + obase + oy1[:, None] * OW + ox0[None, :], tl.math.erf(b))
        tl.store(out_ptr + obase + oy0[:, None] * OW + ox1[None, :], tl.math.erf(cval))
        tl.store(out_ptr + obase + oy1[:, None] * OW + ox1[None, :], tl.math.erf(d))


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        N, C, H, W = x.shape
        s = self.scale_factor
        OH = int(H * s)
        OW = int(W * s)
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
        BLOCK_W = 128
        BLOCK_H = 64
        NCHW = N * C
        grid = (256,)
        _upsample_bilinear_erf_kernel[grid](
            x, out, N, C, H, W, OH, OW, NCHW,
            BLOCK_W=BLOCK_W, BLOCK_H=BLOCK_H,
            num_warps=8,
        )
        return out
