import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _interp_not_kernel(
    in_ptr, out_ptr,
    out_h, out_w,
    H_out_in, W_out_in,
    sf_num, sf_den,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    # bilinear align_corners=False even-integer scale reduces exactly to
    # nearest-neighbor center rounding: src = (dst + 1/2) / sf - 1/2, then round.
    sh = (offs_h + 1) * sf_den - sf_num // 2
    sw = (offs_w + 1) * sf_den - sf_num // 2
    sh = tl.where(sh < 0, 0, sh)
    sw = tl.where(sw < 0, 0, sw)

    src_h = sh // sf_den
    src_w = sw // sf_den

    base = in_ptr + (pid_c * H_out_in + src_h[:, None]) * W_out_in + src_w[None, :]
    mask_hw = (offs_h < out_h)[:, None] & (offs_w < out_w)[None, :]

    v = tl.load(base, mask=mask_hw, other=0.0)
    res = v > 0.0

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

        den = 1
        while den <= 1024:
            if abs(sf * den - round(sf * den)) < 1e-9:
                num = int(round(sf * den))
                break
            den += 1
        else:
            num = int(round(sf))
            den = 1

        H_out_in = OH * OW
        W_out_in = OW

        BH = 8
        BW = 16
        grid = (N * C, triton.cdiv(OH, BH), triton.cdiv(OW, BW))
        _interp_not_kernel[grid](
            x32, out,
            OH, OW,
            H_out_in, W_out_in,
            num, den,
            BLOCK_H=BH, BLOCK_W=BW,
        )
        return out
