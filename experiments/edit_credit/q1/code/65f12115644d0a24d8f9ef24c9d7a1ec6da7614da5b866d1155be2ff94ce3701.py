import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(
    Xp, Op,
    B, C, H, W,
    K, KH, KW,
    shift,
    BLOCK: tl.constexpr,
):
    # axis0: (b, c, k)   axis1: (p, x0)   p = patch row, x0 = start column of a W-tile
    ax0 = tl.program_id(0)
    ax1 = tl.program_id(1)

    b = ax0 // (C * K)
    rem = ax0 % (C * K)
    c = rem // K
    k = rem % K

    x0 = ax1 // W
    p = ax1 % W
    y = p // W  # output patch row

    n = x0 + tl.arange(0, BLOCK)
    mask = n < W

    # roll by shift on H and W: src_h = (y + kh + shift) % H, src_w = (n + kw + shift) % W
    src_row = ((y + k * KH + shift) % H) * W
    src_col = (n + k * KW + shift) % W
    src_idx = src_row + src_col

    xoff = ((b * C + c) * H * W + src_idx).to(tl.int64)
    v = tl.load(Xp + xoff, mask=mask)

    # output index: row = ((b*C + c)*K + k) * (H*W) + p, then + n
    ooff = ((((b * C + c) * K + k) * H * W + p) * W + n).to(tl.int64)
    tl.store(Op + ooff, v, mask=mask)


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
        K = KH * KW
        shift = self.shift_amount % H if H > 0 else 0

        out = torch.empty((B, C * K, H * W), dtype=x.dtype, device=x.device)

        BLOCK = max(triton.next_power_of_2(W), 1)
        grid = (B * C * K, H * W)
        _roll_unfold_kernel[grid](
            x, out,
            B, C, H, W,
            K, KH, KW,
            shift,
            BLOCK=BLOCK,
        )
        return out
