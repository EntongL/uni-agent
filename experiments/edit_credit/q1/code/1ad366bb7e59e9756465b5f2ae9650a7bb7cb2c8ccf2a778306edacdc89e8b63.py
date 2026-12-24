import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_deg2rad_kernel(Xp, Yp, Op,
                        XSTRIDE_C, XSTRIDE_H, XSTRIDE_W,
                        YSTRIDE_H, YSTRIDE_W,
                        OSTRIDE_C, OSTRIDE_H, OSTRIDE_W,
                        NC, NH, NW,
                        DEGRE2RAD,
                        BLOCK_C: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_w = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_c = tl.program_id(2)

    off_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    off_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    xc = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    mask_c = xc < NC
    mask_h = off_h < NH
    mask_w = off_w < NW

    off_c3 = xc[:, None, None]
    off_h3 = off_h[None, :, None]
    off_w3 = off_w[None, None, :]
    off_h2 = off_h[:, None]
    off_w2 = off_w[None, :]

    x_off = off_c3 * XSTRIDE_C + off_h3 * XSTRIDE_H + off_w3 * XSTRIDE_W
    y_off = off_h2 * YSTRIDE_H + off_w2 * YSTRIDE_W  # 2D (BH, BW), broadcast over c

    mask3 = (mask_c[:, None, None]) & (mask_h[None, :, None]) & (mask_w[None, None, :])
    ymask2 = (mask_h[:, None]) & (mask_w[None, :])

    x_vals = tl.load(Xp + x_off, mask=mask3)
    y_vals = tl.load(Yp + y_off, mask=ymask2)
    y_vals = tl.broadcast_to(y_vals[None, :, :], (BLOCK_C, BLOCK_H, BLOCK_W))

    res = x_vals * y_vals
    res = res * DEGRE2RAD

    o_off = off_c3 * OSTRIDE_C + off_h3 * OSTRIDE_H + off_w3 * OSTRIDE_W
    tl.store(Op + o_off, res, mask=mask3)


_DEG2RAD = 3.14159265358979323846 / 180.0


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)

        NC = N * C
        HWM = H * W

        xr = x.reshape(NC, H, W)
        y_hw = y[0, 0]  # (H, W)
        out_r = out.reshape(NC, H, W)

        BLOCK_C = 4
        BLOCK_H = 16
        BLOCK_W = 32

        grid = (triton.cdiv(W, BLOCK_W), triton.cdiv(H, BLOCK_H), triton.cdiv(NC, BLOCK_C))

        _mul_deg2rad_kernel[grid](
            xr, y_hw, out_r,
            HWM, W, 1,
            W, 1,
            HWM, W, 1,
            NC, H, W,
            _DEG2RAD,
            BLOCK_C=BLOCK_C, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out


def get_inputs():
    x = torch.randn(1, 3, 224, 224)
    y = torch.rand(1, 1, 224, 224)
    return [x, y]


def get_init_inputs():
    return [get_inputs()[0].shape]
