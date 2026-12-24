import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _maxpool_leaky_elu_kernel(
    X, OUT,
    N, C, H, W, OH, OW,
    KH, KW,
    BH, BW,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    x_base = X + (pid_n * C + pid_c).to(tl.int64) * H * W

    oh = pid_h
    ow = pid_w
    sh = (oh * BH - (BH - 1)).to(tl.int32)
    sw = (ow * BW - (BW - 1)).to(tl.int32)

    offs_h = tl.arange(0, KH)
    offs_w = tl.arange(0, KW)
    # window element coords (h, w)
    wh = sh + offs_h[:, None]
    ww = sw + offs_w[None, :]

    base = x_base + wh * W + ww
    mask = (offs_h[:, None] < KH) & (offs_w[None, :] < KW) & \
           (wh >= 0) & (wh < H) & (ww >= 0) & (ww < W)

    vals = tl.load(base, mask=mask, other=float('-inf'))

    m = tl.max(vals, 0)

    # LeakyReLU with negative_slope = 0.01
    m = tl.where(m < 0, 0.01 * m, m)

    # ELU with alpha = 1.0
    m = tl.where(m < 0, 1.0 * (tl.exp(m) - 1.0), m)

    out_idx = (pid_n * C + pid_c).to(tl.int64) * OH * OW + oh * OW + ow
    tl.store(OUT + out_idx, m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        if isinstance(kernel_size, (tuple, list)):
            self.kh = int(kernel_size[0])
            self.kw = int(kernel_size[1])
        else:
            self.kh = int(kernel_size)
            self.kw = int(kernel_size)

    def forward(self, x):
        N, C, H, W = x.shape
        kh, kw = self.kh, self.kw
        # MaxPool2d default: stride = kernel_size, no padding
        bh, bw = kh, kw
        OH = (H - kh) // bh + 1
        OW = (W - kw) // bw + 1

        out = torch.empty((N, C, OH, OW), dtype=x.dtype, device=x.device)

        grid = (N, C, OH, OW)
        _maxpool_leaky_elu_kernel[grid](
            x, out,
            N, C, H, W, OH, OW,
            kh, kw,
            bh, bw,
        )
        return out
