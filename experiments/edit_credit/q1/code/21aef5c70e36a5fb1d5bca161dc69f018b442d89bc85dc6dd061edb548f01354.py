import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_cat_kernel(x1_ptr, x2_ptr, out_ptr, B, C, H, W,
                    in_b_stride, in_c_stride, in_h_stride, in_w_stride,
                    out_b_stride, out_c_stride, out_h_stride, out_w_stride,
                    BROW: tl.constexpr, BLOCK: tl.constexpr):
    # One program per (c, h, w) tile; broadcast over batch b.
    # out[b, c, h, w] = GLU(x1[b, c, h, w]); out[b, c+C, h, w] = GLU(x2[...])
    pid = tl.program_id(0)

    w = pid % W
    rem = pid // W
    h = rem % H
    c = rem // H

    b = tl.arange(0, BROW)
    bmask = b < B
    bstride = b * in_b_stride
    bstride_o = b * out_b_stride

    in_off = bstride[:, None] + (c * in_c_stride + h * in_h_stride + w * in_w_stride)[None, :]
    in_goff = bstride[:, None] + ((c + C) * in_c_stride + h * in_h_stride + w * in_w_stride)[None, :]

    d1 = tl.load(x1_ptr + in_off, mask=bmask[:, None])
    g1 = tl.load(x1_ptr + in_goff, mask=bmask[:, None])
    d2 = tl.load(x2_ptr + in_off, mask=bmask[:, None])
    g2 = tl.load(x2_ptr + in_goff, mask=bmask[:, None])

    y1 = d1 * tl.sigmoid(g1)
    y2 = d2 * tl.sigmoid(g2)

    out_off = bstride_o[:, None] + (c * out_c_stride + h * out_h_stride + w * out_w_stride)[None, :]
    tl.store(out_ptr + out_off, y1, mask=bmask[:, None])
    out_off2 = bstride_o[:, None] + ((c + C) * out_c_stride + h * out_h_stride + w * out_w_stride)[None, :]
    tl.store(out_ptr + out_off2, y2, mask=bmask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_channels, dim):
        super().__init__()
        self.in_channels = in_channels
        self.dim = dim

    def forward(self, x1, x2):
        B, C2, H, W = x1.shape
        C = C2 // 2
        out = torch.empty((B, 2 * C, H, W), device=x1.device, dtype=x1.dtype)

        n_tile = C * H * W
        BROW = 16

        _glu_cat_kernel[(n_tile,)](
            x1, x2, out, B, C, H, W,
            x1.stride(0), x1.stride(1), x1.stride(2), x1.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            BROW=BROW, BLOCK=1,
        )
        return out
