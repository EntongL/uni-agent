import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _interp_not_kernel(
    in_ptr, out_ptr,
    in_h, in_w, out_h, out_w,
    C, H_out_in, W_out_in, HW,
    SCALE_F,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    x_out_h = (offs_h.to(tl.float32) + 0.5) * SCALE_F - 0.5
    x_out_w = (offs_w.to(tl.float32) + 0.5) * SCALE_F - 0.5

    x_in_h = (x_out_h + 0.5) / SCALE_F - 0.5
    x_in_w = (x_out_w + 0.5) / SCALE_F - 0.5

    h0 = tl.floor(x_in_h).to(tl.int32)
    w0 = tl.floor(x_in_w).to(tl.int32)
    fh = x_in_h - h0.to(tl.float32)
    fw = x_in_w - w0.to(tl.float32)
    h1 = h0 + 1
    w1 = w0 + 1

    wl = 1.0 - fh
    wr = fh
    wt = 1.0 - fw
    wb = fw

    mask_hw = (offs_h < out_h)[:, None] & (offs_w < out_w)[None, :]

    h0c = pid_c * H_out_in + h0[:, None]
    h1c = pid_c * H_out_in + h1[:, None]
    w0c = w0[None, :]
    w1c = w1[None, :]

    x00 = tl.load(in_ptr + h0c * W_out_in + w0c, mask=mask_hw, other=0.0)
    x01 = tl.load(in_ptr + h0c * W_out_in + w1c, mask=mask_hw, other=0.0)
    x10 = tl.load(in_ptr + h1c * W_out_in + w0c, mask=mask_hw, other=0.0)
    x11 = tl.load(in_ptr + h1c * W_out_in + w1c, mask=mask_hw, other=0.0)

    res = (wl * wt * x00 + wl * wb * x10 + wr * wt * x01 + wr * wb * x11) > 0.0

    out_off = ((pid_c * H_out_in + offs_h[:, None]) * W_out_in + offs_w[None, :])
    tl.store(out_ptr + out_off, res, mask=mask_hw)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode, align_corners):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x):
        N, C, H, W = x.shape
        sf = self.scale_factor
        OH = int(round(H * sf))
        OW = int(round(W * sf))

        x32 = x.contiguous().float()
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=torch.bool)

        HW = H * W
        H_out_in = OH * OW
        W_out_in = OW
        SCALE_F = float(sf)

        BH = 8
        BW = 16
        grid = (N * C, triton.cdiv(OH, BH), triton.cdiv(OW, BW))
        _interp_not_kernel[grid](
            x32, out,
            H, W, OH, OW,
            C, H_out_in, W_out_in, HW,
            SCALE_F,
            BLOCK_H=BH, BLOCK_W=BW,
        )
        return out
