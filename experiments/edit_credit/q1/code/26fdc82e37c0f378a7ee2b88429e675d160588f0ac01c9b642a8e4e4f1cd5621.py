import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_maxpool_lrelu_elu(
    x_ptr, y_ptr,
    C, H, W, Ho, Wo,
    KH, KW,
    N_BW,
    BLOCK_H, BLOCK_W,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    flat = tl.program_id(2)

    bh = flat // N_BW
    bw = flat % N_BW

    x_base = (n * C + c) * H * W
    y_base = (n * C + c) * Ho * Wo

    offs_h = bh * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = bw * BLOCK_W + tl.arange(0, BLOCK_W)

    hmask = offs_h < Ho
    wmask = offs_w < Wo

    acc = tl.full([BLOCK_H, BLOCK_W], float('-inf'), tl.float32)
    for kh in range(KH):
        for kw in range(KW):
            src_h = offs_h + kh
            src_w = offs_w + kw
            smask = (src_h < H) & (src_w < W)
            ptr = x_ptr + x_base + src_h[:, None] * W + src_w[None, :]
            v = tl.load(ptr, mask=smask, other=float('-inf'))
            acc = tl.maximum(acc, v)

    # LeakyReLU negative_slope=0.01
    acc = tl.where(acc < 0, acc * 0.01, acc)
    # ELU alpha=1.0: out = max(0, x) + min(0, exp(x) - 1)
    e = tl.exp(acc)
    out = tl.maximum(acc, 0.0) + tl.minimum(e - 1.0, 0.0)

    yptr = y_ptr + y_base + offs_h[:, None] * Wo + offs_w[None, :]
    tl.store(yptr, out.to(y_ptr.dtype.element_ty),
             mask=hmask[:, None] & wmask[None, :])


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
        Ho = H - kh + 1
        Wo = W - kw + 1

        y = torch.empty((N, C, Ho, Wo), device=x.device, dtype=x.dtype)
        if Wo <= 0 or Ho <= 0:
            return y

        BLOCK_H = 8
        BLOCK_W = 128
        n_bh = triton.cdiv(Ho, BLOCK_H)
        n_bw = triton.cdiv(Wo, BLOCK_W)
        n_flat = n_bh * n_bw

        grid = (N, C, n_flat)
        _fused_maxpool_lrelu_elu[grid](
            x, y, C, H, W, Ho, Wo, kh, kw,
            n_bw, BLOCK_H, BLOCK_W,
        )
        return y
