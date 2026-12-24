import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _pad_addcmul_kernel(X, W, Out, value,
                        M, C, H, Wd,
                        pad_h, pad_w,
                        OUT_H, OUT_W,
                        sx_m, sx_c, sx_h, sx_w,
                        sw_m, sw_c, sw_h, sw_w,
                        so_m, so_c, so_h, so_w,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    n_out = M * C * OUT_H * OUT_W

    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_out

    # decompose linear index into (m, c, oh, ow)
    ohw = offs // (M * C)
    mc = offs % (M * C)
    oh = ohw // OUT_W
    ow = ohw % OUT_W
    c = mc // M
    m = mc % M

    # padded coordinates in the input
    ih = oh - pad_h
    iw = ow - pad_w
    valid = (ih >= 0) & (iw >= 0) & (ih < H) & (iw < Wd)

    in_off = m * sx_m + c * sx_c + ih * sx_h + iw * sx_w
    x = tl.load(X + in_off, mask=mask & valid, other=0.0)
    x = tl.where(mask & valid, x, value)

    w_off = m * sw_m + c * sw_c + oh * sw_h + ow * sw_w
    w = tl.load(W + w_off, mask=mask)

    y = x + w * x

    o_off = m * so_m + c * so_c + oh * so_h + ow * so_w
    tl.store(Out + o_off, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height, value, input_shape, weight_shape):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height
        self.value = value
        self.input_shape = input_shape
        self.weight_shape = weight_shape
        self.weight = nn.Parameter(torch.randn(weight_shape))

    def forward(self, x):
        M, C, H, Wd = x.shape
        pad_h = self.pad_height
        pad_w = self.pad_width
        OUT_H = H + 2 * pad_h
        OUT_W = Wd + 2 * pad_w
        out = torch.empty((M, C, OUT_H, OUT_W), dtype=x.dtype, device=x.device)

        sx = x.stride()
        sw = self.weight.stride()
        so = out.stride()

        BLOCK_SIZE = 1024
        n_out = M * C * OUT_H * OUT_W
        grid = (triton.cdiv(n_out, BLOCK_SIZE),)

        _pad_addcmul_kernel[grid](
            x, self.weight, out, float(self.value),
            M, C, H, Wd,
            pad_h, pad_w,
            OUT_H, OUT_W,
            sx[0], sx[1], sx[2], sx[3],
            sw[0], sw[1], sw[2], sw[3],
            so[0], so[1], so[2], so[3],
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
