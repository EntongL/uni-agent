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

    # pad coordinates in the input
    ih = oh - pad_h
    iw = ow - pad_w
    valid = (ih >= 0) & (iw >= 0) & (ih < H) & (iw < Wd)

    in_lin = ((m * C + c) * H + ih) * Wd + iw
    x = tl.load(X + in_lin, mask=mask & valid, other=0.0)
    x = tl.where(mask & valid, x, value)

    w = tl.load(W + offs, mask=mask, other=0.0)

    y = x + w * x
    tl.store(Out + offs, y, mask=mask)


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

        BLOCK_SIZE = 1024
        n_out = M * C * OUT_H * OUT_W
        grid = (triton.cdiv(n_out, BLOCK_SIZE),)

        _pad_addcmul_kernel[grid](
            x, self.weight, out, float(self.value),
            M, C, H, Wd,
            pad_h, pad_w,
            OUT_H, OUT_W,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
