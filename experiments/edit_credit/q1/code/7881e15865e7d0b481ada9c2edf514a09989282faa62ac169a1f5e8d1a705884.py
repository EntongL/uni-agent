import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_lrelu_elu_scalar(
    x_ptr, y_ptr,
    C, H, W, Wo,
    KH, KW,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    h = tl.program_id(2)

    # single-row vector (constexpr extent 1) so every tl.arange is a tl.constexpr
    hrow = tl.arange(0, 1)

    x_base = (n * C + c) * H * W
    y_base = (n * C + c) * Wo

    acc = tl.full([1], float('-inf'), tl.float32)
    for kh in range(KH):
        for kw in range(KW):
            src = x_base + (h + kh) * W + kw
            v = tl.load(x_ptr + src + hrow)
            acc = tl.maximum(acc, v)

    # LeakyReLU negative_slope=0.01
    acc = tl.where(acc < 0, acc * 0.01, acc)
    # ELU alpha=1.0: out = max(0, x) + min(0, exp(x) - 1)
    e = tl.exp(acc)
    out = tl.maximum(acc, 0.0) + tl.minimum(e - 1.0, 0.0)

    tl.store(y_ptr + y_base + hrow, out.to(y_ptr.dtype.element_ty))


@triton.jit
def _maxpool_lrelu_elu_tile(
    x_ptr, y_ptr,
    C, H, W, Wo,
    KH, KW,
    BLOCK_W,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    h = tl.program_id(2)

    x_base = (n * C + c) * H * W
    y_base = (n * C + c) * Wo

    offs_w = tl.arange(0, BLOCK_W)
    wmask = offs_w < Wo

    acc = tl.full([BLOCK_W], float('-inf'), tl.float32)
    for kh in range(KH):
        for kw in range(KW):
            src_w = offs_w + kw
            smask = src_w < W
            v = tl.load(x_ptr + x_base + (h + kh) * W + src_w,
                        mask=smask, other=float('-inf'))
            acc = tl.maximum(acc, v)

    acc = tl.where(acc < 0, acc * 0.01, acc)
    e = tl.exp(acc)
    out = tl.maximum(acc, 0.0) + tl.minimum(e - 1.0, 0.0)

    tl.store(y_ptr + y_base + offs_w, out.to(y_ptr.dtype.element_ty), mask=wmask)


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

        grid = (N, C, Ho)
        if Wo <= 256:
            _maxpool_lrelu_elu_scalar[grid](x, y, C, H, W, Wo, kh, kw)
        else:
            _maxpool_lrelu_elu_tile[grid](x, y, C, H, W, Wo, kh, kw, 256)
        return y
