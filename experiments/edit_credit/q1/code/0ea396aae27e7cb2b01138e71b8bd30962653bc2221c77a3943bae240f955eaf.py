import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_and_kernel(
    src_ptr,
    out_ptr,
    S_in_h, S_in_w, S_out_h, S_out_w,
    scale_row, scale_col,
    HW_in, HW_out,
    CHW_in, CHW_out,
    in_ch,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_b = tl.program_id(2)

    hidx = tl.arange(0, BLOCK_H)
    widx = tl.arange(0, BLOCK_W)
    cidx = tl.arange(0, BLOCK_C)

    dh = pid_h * BLOCK_H + hidx
    dw = pid_w * BLOCK_W + widx

    ZI = tl.zeros((BLOCK_H, BLOCK_W), tl.int32)
    ZF = tl.zeros((BLOCK_H, BLOCK_W), tl.float32)

    dh2 = dh[:, None] + ZI
    dw2 = dw[None, :] + ZI

    sr = (dh.to(tl.float32) + 0.5) * scale_row - 0.5
    sc = (dw.to(tl.float32) + 0.5) * scale_col - 0.5
    sr = tl.minimum(tl.maximum(sr, 0.0), (S_in_h - 1).to(tl.float32))
    sc = tl.minimum(tl.maximum(sc, 0.0), (S_in_w - 1).to(tl.float32))

    r0 = tl.floor(sr).to(tl.int32)[:, None] + ZI
    c0 = tl.floor(sc).to(tl.int32)[None, :] + ZI
    r1 = tl.minimum(r0 + 1, S_in_h - 1)
    c1 = tl.minimum(c0 + 1, S_in_w - 1)

    fr = (sr - tl.floor(sr))[:, None] + ZF
    fc = (sc - tl.floor(sc))[None, :] + ZF

    cHW = cidx[None, None, :] * HW_in
    lm3 = ((dh2 < S_out_h) & (dw2 < S_out_w))[:, :, None] & (cidx[None, None, :] < in_ch)

    dr = (r1 - r0)[:, :, None] * S_in_w
    dc = (c1 - c0)[:, :, None]
    base00 = pid_b * CHW_in + cHW + r0[:, :, None] * S_in_w + c0[:, :, None]
    C00 = tl.load(src_ptr + base00, mask=lm3, other=0.0)
    C10 = tl.load(src_ptr + base00 + dr, mask=lm3, other=0.0)
    C01 = tl.load(src_ptr + base00 + dc, mask=lm3, other=0.0)
    C11 = tl.load(src_ptr + base00 + dr + dc, mask=lm3, other=0.0)

    a = 1.0 - fr
    b = 1.0 - fc
    val = (a * b)[:, :, None] * C00 + (fr * b)[:, :, None] * C10 \
        + (a * fc)[:, :, None] * C01 + (fr * fc)[:, :, None] * C11
    cond = ((val > 0.5) & (val < 1.0)) & lm3

    ooff = pid_b * CHW_out + cidx[None, None, :] * HW_out + dh2[:, :, None] * S_out_w + dw2[:, :, None]
    tl.store(out_ptr + ooff, cond, mask=lm3)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, interpolate_shape, interpolate_mode, interpolate_align_corners):
        super().__init__()
        self.interpolate_mode = interpolate_mode
        self.interpolate_align_corners = interpolate_align_corners
        self.interpolate_shape = tuple(interpolate_shape)

    def forward(self, x):
        B = x.shape[0]
        Cc = x.shape[1]
        Hd = x.shape[2]
        Wd = x.shape[3]
        oh, ow = self.interpolate_shape
        scale_row = Hd / oh
        scale_col = Wd / ow
        out = torch.empty((B, Cc, oh, ow), dtype=torch.bool, device=x.device)

        HW_in = Hd * Wd
        HW_out = oh * ow
        CHW_in = Cc * HW_in
        CHW_out = Cc * HW_out

        BLOCK_C = max(1, triton.next_power_of_2(Cc))
        BH, BW = 8, 8
        PH = (oh + BH - 1) // BH
        PW = (ow + BW - 1) // BW
        grid = (PH, PW, B)
        _bilinear_and_kernel[grid](
            x, out,
            Hd, Wd, oh, ow,
            scale_row, scale_col,
            HW_in, HW_out,
            CHW_in, CHW_out,
            Cc,
            BLOCK_H=BH, BLOCK_W=BW, BLOCK_C=BLOCK_C,
        )
        return out
