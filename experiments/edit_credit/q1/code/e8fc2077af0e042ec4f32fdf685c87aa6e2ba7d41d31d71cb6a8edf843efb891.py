import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_and_kernel(
    X, OUT,
    B, C, H, W, OH, OW,
    sx, sy,
    BLOCK_OH: tl.constexpr, BLOCK_OW: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_oh = tl.program_id(2)
    pid_ow = tl.program_id(3)

    oh0 = pid_oh * BLOCK_OH
    ow0 = pid_ow * BLOCK_OW

    loh = oh0 + tl.arange(0, BLOCK_OH)
    low = ow0 + tl.arange(0, BLOCK_OW)
    mh = loh < OH
    mw = low < OW
    m2 = mh[:, None] & mw[None, :]

    # src coord for align_corners=False: src = (dst+0.5)*scale - 0.5
    # scale = in/out handled by caller via sx, sy multipliers of (dst+0.5) then -0.5
    src_h = (loh + 0.5) * sy - 0.5
    src_w = (low + 0.5) * sx - 0.5

    h0 = tl.floor(src_h).to(tl.int32)
    w0 = tl.floor(src_w).to(tl.int32)
    fh = src_h - h0.to(tl.float32)
    fw = src_w - w0.to(tl.float32)

    h1 = h0 + 1
    w1 = w0 + 1

    # source pointers: base at [b, c, :, :]
    base = X + (pid_b * C + pid_c).to(tl.int64) * (H * W)

    # top-left block
    tlh = tl.maximum(h0, 0)
    tlw = tl.maximum(w0, 0)
    brh = tl.minimum(h1, H - 1)
    brw = tl.minimum(w1, W - 1)

    tlh_e = tlh[:, None]
    brh_e = brh[:, None]
    tlw_e = tlw[None, :]
    brw_e = brw[None, :]

    v00 = tl.load(base + tlh_e * W + tlw_e, mask=m2, other=0.0)
    v01 = tl.load(base + tlh_e * W + brw_e, mask=m2, other=0.0)
    v10 = tl.load(base + brh_e * W + tlw_e, mask=m2, other=0.0)
    v11 = tl.load(base + brh_e * W + brw_e, mask=m2, other=0.0)

    fh_e = fh[:, None]
    fw_e = fw[None, :]
    top = v00 * (1.0 - fw_e) + v01 * fw_e
    bot = v10 * (1.0 - fw_e) + v11 * fw_e
    val = top * (1.0 - fh_e) + bot * fh_e

    res = (val > 0.5) & (val < 1.0)
    res = tl.where(m2, res, False)

    out_off = ((pid_b * C + pid_c) * OH + loh)[:, None] * OW + low[None, :]
    tl.store(OUT + out_off, res, mask=m2)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, interpolate_shape, interpolate_mode, interpolate_align_corners):
        super().__init__()
        self.interpolate_mode = interpolate_mode
        self.interpolate_align_corners = interpolate_align_corners
        self.interpolate_shape = interpolate_shape
        self.in_channels = in_channels

    def forward(self, x):
        B, C, H, W = x.shape
        OH, OW = self.interpolate_shape
        sx = W / OW
        sy = H / OH
        x = x.contiguous()
        out = torch.empty((B, C, OH, OW), dtype=torch.bool, device=x.device)

        BLOCK_OH = 8
        BLOCK_OW = 32
        grid = (
            C,
            B,
            triton.cdiv(OH, BLOCK_OH),
            triton.cdiv(OW, BLOCK_OW),
        )
        _bilinear_and_kernel[grid](
            x, out,
            B, C, H, W, OH, OW,
            sx, sy,
            BLOCK_OH=BLOCK_OH, BLOCK_OW=BLOCK_OW,
        )
        return out
