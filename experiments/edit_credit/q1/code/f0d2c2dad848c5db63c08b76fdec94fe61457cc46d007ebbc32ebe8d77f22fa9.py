import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool_lr_elu_kernel(
    x_ptr, y_ptr,
    H, W,
    C, Wc, Hc,
    KH, KW,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    h_mask = offs_h < Hc
    w_mask = offs_w < Wc
    valid = h_mask[:, None] & w_mask[None, :]

    maxv = tl.full((BLOCK_H, BLOCK_W), float("-inf"), tl.float32)
    for kh in tl.static_range(KH):
        for kw in tl.static_range(KW):
            in_h = offs_h * KH + kh
            in_w = offs_w * KW + kw
            ptr = x_ptr + (pid_n * C + pid_c) * (H * W) + in_h[:, None] * W + in_w[None, :]
            mask = valid & (in_h[:, None] < H) & (in_w[None, :] < W)
            val = tl.load(ptr, mask=mask, other=float("-inf"))
            maxv = tl.maximum(maxv, val)

    lr = tl.where(maxv > 0.0, maxv, 0.01 * maxv)
    # F.elu default alpha = 1.0
    elu = tl.where(lr >= 0.0, lr, tl.exp(lr) - 1.0)

    out_off_h = offs_h * Wc + offs_w
    optr = y_ptr + (pid_n * C + pid_c) * (Hc * Wc) + out_off_h
    tl.store(optr, elu, mask=valid)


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

        BLOCK_H = 8
        BLOCK_W = 8
        grid = (n, c, triton.cdiv(hc, BLOCK_H), triton.cdiv(wc, BLOCK_W))
        _pool_lr_elu_kernel[grid](
            x, y,
            h, w,
            c, wc, hc,
            kh, kw,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return y
