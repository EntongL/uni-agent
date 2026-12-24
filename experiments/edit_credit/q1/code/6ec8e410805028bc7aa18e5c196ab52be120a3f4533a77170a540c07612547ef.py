import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(
    X, OUT,
    B, C, H, W, OH, OW,
    KH, KW,
    LEAKY,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    # map pid -> (b, c, oh)
    b = pid // (C * OH)
    rem = pid % (C * OH)
    c = rem // OH
    oh = rem % OH

    base = X + ((b * C + c) * H) * W

    r = tl.arange(0, BLOCK_H)
    w = tl.arange(0, BLOCK_W)

    row = oh * KH + r              # shape (BLOCK_H,)
    col0 = oh * KW                 # scalar
    cmask = w < KW                 # shape (BLOCK_W,)

    m = tl.full((BLOCK_W,), float('-inf'), tl.float32)
    for kw in tl.range(0, KW):
        col = col0 + kw + w        # shape (BLOCK_W,)
        ptr = base + row[:, None] * W + col[None, :]
        lm = (row < H)[:, None] & cmask[None, :]
        x = tl.load(ptr, mask=lm, other=float('-inf'))   # (BLOCK_H, BLOCK_W)
        x = tl.maximum(x, LEAKY * x)                      # leakyrelu
        m = tl.maximum(m, tl.max(x, 0))                   # max over rows

    # elu
    y = tl.where(m >= 0, tl.exp(m) - 1.0, m)

    optr = OUT + ((b * C + c) * OH) * OW + oh * OW + w
    tl.store(optr, y, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        if isinstance(kernel_size, (tuple, list)):
            self.kh = int(kernel_size[0])
            self.kw = int(kernel_size[1])
        else:
            self.kh = int(kernel_size)
            self.kw = int(kernel_size)
        self.in_channels = int(in_channels)

    def forward(self, x):
        B, C, H, W = x.shape
        kh, kw = self.kh, self.kw
        OH = H // kh
        OW = W // kw
        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)
        LEAKY = 0.01
        BLOCK_H = triton.next_power_of_2(max(kh, 1))
        BLOCK_W = triton.next_power_of_2(max(kw, 1))
        grid = (B * C * OH,)
        _maxpool_leakyrelu_elu_kernel[grid](
            x, out, B, C, H, W, OH, OW, kh, kw, LEAKY,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W
        )
        return out
