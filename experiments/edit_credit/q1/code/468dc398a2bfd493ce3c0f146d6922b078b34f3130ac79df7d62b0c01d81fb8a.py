import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_neg_kernel(x_ptr, y_ptr,
                         C, H, W, Hs, Ws, SF,
                         MH: tl.constexpr, MW: tl.constexpr):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    b = tl.program_id(2)

    oh = pid0 * MH + tl.arange(0, MH)
    ow = pid1 * MW + tl.arange(0, MW)
    hm = oh < Hs
    wm = ow < Ws
    m2d = hm[:, None] & wm[None, :]

    ih = oh // SF
    iw = ow // SF

    in_plane = W * Ws
    out_plane = Hs * Ws
    b_off_in = b * C * in_plane
    b_off_out = b * C * out_plane

    for c in range(C):
        # src[b, c, ih, iw]
        src = x_ptr + b_off_in + (c * in_plane) + (ih * Ws)[:, None] + iw[None, :]
        vals = tl.load(src, mask=m2d)
        neg = -vals
        # dst[b, c, oh, ow]
        dst = y_ptr + b_off_out + (c * out_plane) + (oh * Ws)[:, None] + ow[None, :]
        tl.store(dst, neg, mask=m2d)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = int(scale_factor)
        self.mode = mode

    def forward(self, x):
        B, C, H, W = x.shape
        SF = self.scale_factor
        Hs = H * SF
        Ws = W * SF
        y = torch.empty((B, C, Hs, Ws), device=x.device, dtype=x.dtype)

        MH = 32
        MW = 32
        grid = (triton.cdiv(Hs, MH), triton.cdiv(Ws, MW), B)
        _upsample_neg_kernel[grid](x, y, C, H, W, Hs, Ws, SF,
                                   MH=MH, MW=MW)
        return y
