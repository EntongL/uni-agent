import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool_lr_elu_kernel(
    x_ptr, y_ptr,
    H, W, Wc, Hc,
    C,
    kh, kw,
    KH: tl.constexpr,
    KW: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid = tl.program_id(2)

    offs_t = pid * (BH * BW) + tl.arange(0, BH * BW)
    oh = offs_t // Wc
    ow = offs_t % Wc

    in_h = oh * kh
    in_w = ow * kw

    maxv = tl.full((BH * BW,), float("-inf"), tl.float32)
    for i in range(KH * KW):
        a = i % KH
        b = i // KH
        ih = in_h + a
        iw = in_w + b
        mask = (oh < Hc) & (ih < H) & (iw < W)
        ptr = x_ptr + (pid_n * C + pid_c) * (H * W) + ih * W + iw
        val = tl.load(ptr, mask=mask, other=float("-inf"))
        maxv = tl.maximum(maxv, val)

    lr = tl.where(maxv > 0.0, maxv, 0.01 * maxv)
    # F.elu default alpha = 1.0
    elu = tl.where(lr >= 0.0, lr, tl.exp(lr) - 1.0)

    optr = y_ptr + (pid_n * C + pid_c) * (Hc * Wc) + offs_t
    tl.store(optr, elu, mask=offs_t < (Hc * Wc))


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        if isinstance(kernel_size, (tuple, list)):
            self.kh = int(kernel_size[0])
            self.kw = int(kernel_size[1])
        else:
            self.kh = int(kernel_size)
            self.kw = int(kernel_size)

    def forward(self, x):
        x = x.contiguous()
        n, c, h, w = x.shape
        kh, kw = self.kh, self.kw
        sh, sw = kh, kw
        hc = (h - kh) // sh + 1
        wc = (w - kw) // sw + 1
        y = torch.empty((n, c, hc, wc), dtype=x.dtype, device=x.device)

        BH = 8
        BW = 8
        out_size = hc * wc
        grid = (n, c, triton.cdiv(out_size, BH * BW))
        _pool_lr_elu_kernel[grid](
            x, y,
            h, w, wc, hc,
            c,
            kh, kw,
            KH=kh, KW=kw,
            BH=BH, BW=BW,
        )
        return y
