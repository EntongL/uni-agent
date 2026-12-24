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
    B,
    scale_row, scale_col,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_bc = tl.program_id(2)

    dh = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    dw = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    ch = tl.arange(0, BLOCK_C)

    mask_hw = (dh[:, None] < S_out_h) & (dw[None, :] < S_out_w)
    cmask = ch < in_ch

    srow = (dh.to(tl.float32) + 0.5) * scale_row - 0.5
    scol = (dw.to(tl.float32) + 0.5) * scale_col - 0.5
    srow = tl.minimum(tl.maximum(srow, 0.0), (S_in_h - 1).to(tl.float32))
    scol = tl.minimum(tl.maximum(scol, 0.0), (S_in_w - 1).to(tl.float32))

    br = tl.floor(srow).to(tl.int32)[:, None]
    bc_ = tl.floor(scol).to(tl.int32)[None, :]
    fr = (srow - tl.floor(srow))[:, None]
    fc = (scol - tl.floor(scol))[None, :]

    br1 = tl.minimum(br + 1, S_in_h - 1)
    bc1 = tl.minimum(bc_ + 1, S_in_w - 1)

    b = pid_bc
    HW_in = S_in_h * S_in_w
    HW_out = S_out_h * S_out_w
    lm = mask_hw[:, :, None] & cmask[None, None, :]

    C00 = tl.load(src_ptr + (b * in_ch * HW_in + ch[None, None, :] * HW_in
                             + (br[:, :, None] * S_in_w + bc_[:, :, None])), mask=lm, other=0.0)
    C10 = tl.load(src_ptr + (b * in_ch * HW_in + ch[None, None, :] * HW_in
                             + (br1[:, :, None] * S_in_w + bc_[:, :, None])), mask=lm, other=0.0)
    C01 = tl.load(src_ptr + (b * in_ch * HW_in + ch[None, None, :] * HW_in
                             + (br[:, :, None] * S_in_w + bc1[:, :, None])), mask=lm, other=0.0)
    C11 = tl.load(src_ptr + (b * in_ch * HW_in + ch[None, None, :] * HW_in
                             + (br1[:, :, None] * S_in_w + bc1[:, :, None])), mask=lm, other=0.0)

    w00 = ((1 - fr) * (1 - fc))[:, :, None]
    w10 = (fr * (1 - fc))[:, :, None]
    w01 = ((1 - fr) * fc)[:, :, None]
    w11 = (fr * fc)[:, :, None]

    val = w00 * C00 + w10 * C10 + w01 * C01 + w11 * C11
    cond = (val > 0.5) & (val < 1.0) & mask_hw[:, :, None] & cmask[None, None, :]

    ooffs = (b * in_ch * HW_out
             + ch[None, None, :] * HW_out
             + dh[:, :, None] * S_out_w
             + dw[:, :, None])
    tl.store(out_ptr + ooffs, cond, mask=(mask_hw[:, :, None] & cmask[None, None, :]))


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

        BLOCK_C = max(1, triton.next_power_of_2(C))
        BH, BW = 16, 16
        PH = (oh + BH - 1) // BH
        PW = (ow + BW - 1) // BW
        grid = (PH, PW, B)
        _bilinear_and_kernel[grid](
            x, out,
            H, W, oh, ow,
            C, B,
            scale_row, scale_col,
            BLOCK_H=BH, BLOCK_W=BW, BLOCK_C=BLOCK_C,
        )
        return out
