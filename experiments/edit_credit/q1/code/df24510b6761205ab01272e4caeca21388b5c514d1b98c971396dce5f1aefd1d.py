import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_and_kernel(
    src_ptr,
    out_ptr,
    S_in_h, S_in_w, S_out_h, S_out_w,
    in_ch,
    scale_row, scale_col,
    HW_in, HW_out,
    CHW_in, CHW_out,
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

    dh = pid_h * BLOCK_H + hidx            # (BH,)
    dw = pid_w * BLOCK_W + widx            # (BW,)

    # 2D outer tiles (BH,BW)
    RO = dh[:, None] + widx[None, :] * 0   # (BH,BW) rows repeated
    CO = dh[:, None] * 0 + dw[None, :]     # (BH,BW) cols repeated
    valid2 = (RO < S_out_h) & (CO < S_out_w)            # (BH,BW)
    cvalid = cidx < in_ch                                  # (C,)

    # src coords (1D then outer)
    srow1 = (dh.to(tl.float32) + 0.5) * scale_row - 0.5   # (BH,)
    scol1 = (dw.to(tl.float32) + 0.5) * scale_col - 0.5   # (BW,)
    srow1 = tl.minimum(tl.maximum(srow1, 0.0), (S_in_h - 1).to(tl.float32))
    scol1 = tl.minimum(tl.maximum(scol1, 0.0), (S_in_w - 1).to(tl.float32))

    br0 = tl.floor(srow1).to(tl.int32)[:, None]           # (BH,1)
    bc0 = tl.floor(scol1).to(tl.int32)[None, :]           # (1,BW)
    fr0 = (srow1 - tl.floor(srow1))[:, None]              # (BH,1)
    fc0 = (scol1 - tl.floor(scol1))[None, :]              # (1,BW)
    br1 = tl.minimum(br0 + 1, S_in_h - 1)                 # (BH,1)
    bc1 = tl.minimum(bc0 + 1, S_in_w - 1)                 # (1,BW)

    # expand to (BH,BW)
    br0e = br0 + tl.zeros((BLOCK_H, BLOCK_W), tl.int32) * 0
    bc0e = bc0 + tl.zeros((BLOCK_H, BLOCK_W), tl.int32) * 0
    br1e = br1 + tl.zeros((BLOCK_H, BLOCK_W), tl.int32) * 0
    bc1e = bc1 + tl.zeros((BLOCK_H, BLOCK_W), tl.int32) * 0
    # fr0e/fc0e (BH,BW)
    fr_e = (fr0 + tl.zeros((BLOCK_H, BLOCK_W), tl.float32) * 0).to(tl.float32)
    fc_e = (fc0 + tl.zeros((BLOCK_H, BLOCK_W), tl.float32) * 0).to(tl.float32)

    # load offsets: element [b, c, r, col] -> b*CHW_in + c*HW_in + r*S_in_w + col
    base_c = cidx[None, None, :] * HW_in                  # (1,1,C)
    lm3 = (valid2[:, :, None]) & (cvalid[None, None, :])  # (BH,BW,C)

    p00 = (pid_b * CHW_in + base_c
           + (br0e[:, :, None] * S_in_w + bc0e[:, :, None]))
    p10 = (pid_b * CHW_in + base_c
           + (br1e[:, :, None] * S_in_w + bc0e[:, :, None]))
    p01 = (pid_b * CHW_in + base_c
           + (br0e[:, :, None] * S_in_w + bc1e[:, :, None]))
    p11 = (pid_b * CHW_in + base_c
           + (br1e[:, :, None] * S_in_w + bc1e[:, :, None]))

    C00 = tl.load(src_ptr + p00, mask=lm3, other=0.0)
    C10 = tl.load(src_ptr + p10, mask=lm3, other=0.0)
    C01 = tl.load(src_ptr + p01, mask=lm3, other=0.0)
    C11 = tl.load(src_ptr + p11, mask=lm3, other=0.0)

    w00 = ((1.0 - fr_e) * (1.0 - fc_e))[:, :, None]
    w10 = (fr_e * (1.0 - fc_e))[:, :, None]
    w01 = ((1.0 - fr_e) * fc_e)[:, :, None]
    w11 = (fr_e * fc_e)[:, :, None]

    val = w00 * C00 + w10 * C10 + w01 * C01 + w11 * C11    # (BH,BW,C)
    cond = ((val > 0.5) & (val < 1.0)) & lm3               # (BH,BW,C)

    # output offsets: [b, c, oh, ow] -> b*CHW_out + c*HW_out + RO*S_out_w + CO
    ooff = (pid_b * CHW_out + base_c
            + (RO[:, :, None] * S_out_w + CO[:, :, None]))
    tl.store(out_ptr + ooff, cond, mask=lm3)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, interpolate_shape, interpolate_mode, interpolate_align_corners):
        super().__init__()
        self.interpolate_mode = interpolate_mode
        self.interpolate_align_corners = interpolate_align_corners
        self.interpolate_shape = tuple(interpolate_shape)

    def forward(self, x):
        B, C, H, W = x.shape
        oh, ow = self.interpolate_shape
        scale_row = H / oh
        scale_col = W / ow
        out = torch.empty((B, C, oh, ow), dtype=torch.bool, device=x.device)

        HW_in = H * W
        HW_out = oh * ow
        CHW_in = C * HW_in
        CHW_out = C * HW_out

        BLOCK_C = max(1, triton.next_power_of_2(C))
        BH, BW = 16, 16
        PH = (oh + BH - 1) // BH
        PW = (ow + BW - 1) // BW
        grid = (PH, PW, B)
        _bilinear_and_kernel[grid](
            x, out,
            H, W, oh, ow,
            C,
            scale_row, scale_col,
            HW_in, HW_out,
            CHW_in, CHW_out,
            BLOCK_H=BH, BLOCK_W=BW, BLOCK_C=BLOCK_C,
        )
        return out
