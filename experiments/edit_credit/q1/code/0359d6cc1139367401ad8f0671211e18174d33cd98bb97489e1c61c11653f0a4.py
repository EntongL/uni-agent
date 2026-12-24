import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(
    x_ptr, out_ptr,
    B, C, H, W, KH, KW,
    sH, sW,
    BLOCK_M: tl.constexpr,
):
    # Each program handles one (batch, channel) image and writes all of its
    # unfold output rows: out[b, c, kh*KW + kw, pos] = x[b, c, (pos//W + kh - sH) % H, (pos%W + kw - sW) % W]
    # which is exactly torch.roll(x, shifts=(sH, sW), dims=(2,3)) followed by
    # F.unfold with a (KH, KW) kernel.
    b = tl.program_id(0)
    c = tl.program_id(1)
    ckkw = KH * KW
    WOUT = H * W
    M = ckkw * WOUT

    offs_m = tl.arange(0, BLOCK_M)
    for base in tl.range(0, M, BLOCK_M):
        m = base + offs_m
        mask = m < M
        kh = m // (KW * WOUT)
        kw = (m % (KW * WOUT)) // WOUT
        pos = m % WOUT
        ih = pos // W
        iw = pos % W
        src_h = (ih + kh - sH) % H
        src_w = (iw + kw - sW) % W
        src_off = ((b * C + c) * H + src_h) * W + src_w
        val = tl.load(x_ptr + src_off, mask=mask)
        tl.store(out_ptr + ((b * C + c) * M + m), val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift_amount, batch_size, input_channels, kernel_size, height, width):
        super().__init__()
        self.shift_amount = shift_amount
        self.batch_size = batch_size
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.height = height
        self.width = width

    def forward(self, x):
        B, C, H, W = x.shape
        KH, KW = self.kernel_size
        sH = self.shift_amount
        sW = self.shift_amount
        WOUT = H * W
        out = torch.empty((B, C * KH * KW, WOUT), device=x.device, dtype=x.dtype)
        BLOCK_M = 1024
        grid = (B, C, 1)
        _roll_unfold_kernel[grid](x, out, B, C, H, W, KH, KW, sH, sW, BLOCK_M=BLOCK_M)
        return out
