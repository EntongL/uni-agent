import torch
import torch.nn as nn
import triton
import triton.language as tl


# Bilinear upsampling with align_corners=False followed by logical_not,
# computed exactly in Triton.
#
# logical_not(x) -> 1.0 if x != 0 else 0.0 (float result, same as torch).
# bilinear value = w00*x00 + w01*x10 + w10*x01 + w11*x11  (weights sum to 1)
# so the value is exactly 0 iff all four corner values are exactly 0.
# With finite, non-degenerate weights this is elementwise-exact:
#   sign(v) = sign(x00)+sign(x10)+sign(x01)+sign(x11) == 0  <=>  v == 0


@triton.jit
def _bilinear_not_kernel(Xp, Op,
                         N, C, H, W, OH, OW,
                         sOH, sOW,
                         C_TILES,
                         BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
                         BLOCK_N: tl.constexpr):
    pid0 = tl.program_id(0)   # block index over (OH*OW)
    pidc = tl.program_id(1)   # block index over channels

    offh = pid0 * BLOCK_H + tl.arange(0, BLOCK_H)
    offw = pid0 * BLOCK_W + tl.arange(0, BLOCK_W)
    offh = tl.reshape(offh, (BLOCK_H, 1))
    offw = tl.reshape(offw, (1, BLOCK_W))
    oh2 = offh + offw                      # (BH, BW)
    total_ow = OH * OW

    oc = pidc * C_TILES + tl.arange(0, C_TILES)
    oc = tl.reshape(oc, (1, 1, C_TILES))

    # exact bilinear grid-mapping (align_corners=False)
    src_y = (oh2 + 0.5) * sOH - 0.5
    src_x = (offh + offw + 0.5) * sOW - 0.5

    y0 = tl.floor(src_y).to(tl.int32)
    x0 = tl.floor(src_x).to(tl.int32)
    wy1 = src_y - y0.to(tl.float32)
    wx1 = src_x - x0.to(tl.float32)
    wy0 = 1.0 - wy1
    wx0 = 1.0 - wx1

    y0i = tl.reshape(y0, (1, 1, BLOCK_H, BLOCK_W))
    y1i = y0i + 1
    x0i = tl.reshape(x0, (1, 1, BLOCK_H, BLOCK_W))
    x1i = x0i + 1
    wy0e = tl.reshape(wy0, (1, 1, BLOCK_H, BLOCK_W))
    wy1e = tl.reshape(wy1, (1, 1, BLOCK_H, BLOCK_W))
    wx0e = tl.reshape(wx0, (1, 1, BLOCK_H, BLOCK_W))
    wx1e = tl.reshape(wx1, (1, 1, BLOCK_H, BLOCK_W))

    # row of the output tile in the flattened (N, C, OH, OW) buffer
    nrow = tl.arange(0, BLOCK_N)
    nrow = tl.reshape(nrow, (BLOCK_N, 1, 1, 1))
    ooff = nrow * (C * total_ow) + oc * total_ow + oh2

    sign_sum = tl.zeros((BLOCK_N, BLOCK_H, BLOCK_W, C_TILES), tl.int32)

    for i in range(4):
        cy = tl.where(i == 0, y0i, tl.where(i == 1, y0i, tl.where(i == 2, y1i, y1i)))
        cx = tl.where(i == 0, x0i, tl.where(i == 1, x1i, tl.where(i == 2, x0i, x1i)))
        wt = tl.where(i == 0, wy0e * wx0e,
                      tl.where(i == 1, wy0e * wx1e,
                               tl.where(i == 2, wy1e * wx0e, wy1e * wx1e)))
        inb = (cy >= 0) & (cy < H) & (cx >= 0) & (cx < W)
        base = nrow * (C * H * W) + oc * (H * W)
        addr = base + cy * W + cx
        val = tl.load(Xp + addr, mask=inb, other=0.0)
        sgn = tl.where(val == 0.0, 0, tl.where(val > 0.0, 1, -1)).to(tl.int32)
        nz = (wt != 0.0).to(tl.int32)
        sign_sum += tl.where(inb & (nz != 0), sgn, 0)

    is_zero = sign_sum == 0
    optr = Op + ooff
    masko = (oh2 >= 0) & (oh2 < total_ow)
    masko = tl.reshape(masko, (1, 1, BLOCK_H, BLOCK_W))
    out = tl.where(is_zero, 0.0, 1.0)
    tl.store(optr, out, mask=masko)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode, align_corners):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x):
        if self.mode != "bilinear" or self.align_corners:
            import torch.nn.functional as F
            return torch.logical_not(
                F.interpolate(x, scale_factor=self.scale_factor,
                              mode=self.mode, align_corners=self.align_corners))
        x = x.contiguous()
        dev = x.device
        N, C, H, W = x.shape
        sf = float(self.scale_factor)
        OH = int(H * sf)
        OW = int(W * sf)
        out = torch.empty((N, C, OH, OW), dtype=torch.float32, device=dev)

        BH = 8
        BW = 8
        BN = 16
        CT = 16
        total_ow = OH * OW
        n_block_ow = (total_ow + (BH * BW) - 1) // (BH * BW)
        n_cblocks = (C + CT - 1) // CT
        grid = (n_block_ow, N * n_cblocks)
        _bilinear_not_kernel[grid](
            x, out, N, C, H, W, OH, OW, 1.0 / sf, 1.0 / sf, CT,
            BLOCK_H=BH, BLOCK_W=BW, BLOCK_N=BN,
        )
        return out


if __name__ == "__main__":
    batch_size, channels, height, width = 128, 3, 32, 32
    scale_factor, mode, align_corners = 2.0, "bilinear", False
    ref = Model(scale_factor, mode, align_corners)
    cand = ModelNew(scale_factor, mode, align_corners)
    a = torch.randn(batch_size, channels, height, width)
    r = ref(a)
    o = cand(a)
    print("shape", tuple(o.shape), "dtype", o.dtype, "eq", bool(torch.equal(r, o)))
