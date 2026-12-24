import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_cat_kernel(x1_ptr, x2_ptr, out_ptr, B, C, H, W,
                    in_b_stride, in_c_stride, in_h_stride, in_w_stride,
                    out_b_stride, out_c_stride, out_h_stride, out_w_stride,
                    BROW: tl.constexpr, BW: tl.constexpr):
    # 2D grid (pid_w, pid_c): each program handles a batch x W-tile block for one c.
    # out[b, c, h, w] = GLU(x1[b, c, h, w]); out[b, c+C, h, w] = GLU(x2[...])
    pid_w = tl.program_id(0)
    pid_c = tl.program_id(1)

    c = pid_c
    w = pid_w * BW + tl.arange(0, BW)
    wmask = w < W
    rem = c * H * W + w
    h = rem // W

    b = tl.arange(0, BROW)
    bmask = b < B
    bstride = b * in_b_stride
    bstride_o = b * out_b_stride
    m2 = bmask[:, None] & wmask[None, :]

    in_off = bstride[:, None] + (c * in_c_stride + h * in_h_stride + w * in_w_stride)[None, :]
    in_goff = bstride[:, None] + ((c + C) * in_c_stride + h * in_h_stride + w * in_w_stride)[None, :]

    d1 = tl.load(x1_ptr + in_off, mask=m2)
    g1 = tl.load(x1_ptr + in_goff, mask=m2)
    d2 = tl.load(x2_ptr + in_off, mask=m2)
    g2 = tl.load(x2_ptr + in_goff, mask=m2)

    y1 = d1 * tl.sigmoid(g1)
    y2 = d2 * tl.sigmoid(g2)

    out_off = bstride_o[:, None] + (c * out_c_stride + h * out_h_stride + w * out_w_stride)[None, :]
    tl.store(out_ptr + out_off, y1, mask=m2)
    out_off2 = bstride_o[:, None] + ((c + C) * out_c_stride + h * out_h_stride + w * out_w_stride)[None, :]
    tl.store(out_ptr + out_off2, y2, mask=m2)


class ModelNew(nn.Module):
    def __init__(self, in_channels, dim):
        super().__init__()
        self.in_channels = in_channels
        self.dim = dim

    def forward(self, x1, x2):
        B, C2, H, W = x1.shape
        C = C2 // 2
        out = torch.empty((B, 2 * C, H, W), device=x1.device, dtype=x1.dtype)

        BROW = 16
        BW = 128
        n_w = (W + BW - 1) // BW
        grid = (n_w, C)

        _glu_cat_kernel[grid](
            x1, x2, out, B, C, H, W,
            x1.stride(0), x1.stride(1), x1.stride(2), x1.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            BROW=BROW, BW=BW,
        )
        return out
