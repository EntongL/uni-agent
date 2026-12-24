import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(
    Xp,
    Op,
    C,
    H,
    W,
    kH,
    kW,
    shift,
    K,
    TILE: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_i = tl.program_id(1)
    b = pid_b
    i = pid_i

    # circular (rolled) spatial index for the patch top-left corner
    src_h = (i - shift) % H

    base_x = Xp + b * C * H * W
    base_o = Op + (b * H + i) * (W * K)

    for jj in tl.range(0, W * K):
        j = jj // K
        k = jj % K
        src_w = (j - shift) % W

        offs = tl.arange(0, TILE)
        mask = offs < K

        # row-major unfold: patch element order = (r, c, cch)
        r = offs // (kW * C)
        c = (offs // C) % kW
        cch = offs % C

        h = src_h + r
        w = src_w + c

        # X is contiguous (B, C, H, W)
        xval = tl.load(base_x + cch * H * W + h * W + w, mask=mask)
        tl.store(base_o + jj * K + offs, xval, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift_amount, batch_size, input_channels, kernel_size, height, width):
        super().__init__()
        self.shift_amount = shift_amount
        self.batch_size = batch_size
        self.input_channels = input_channels
        self.kH = kernel_size[0]
        self.kW = kernel_size[1]
        self.height = height
        self.width = width

    def forward(self, x):
        B, C, H, W = x.shape
        kH, kW = self.kH, self.kW
        K = kH * kW * C
        out = torch.empty((B, H * W, K), dtype=x.dtype, device=x.device)
        if out.numel() == 0:
            return out
        tile = triton.next_power_of_2(K)
        grid = (B, H)
        _roll_unfold_kernel[grid](
            x, out, C, H, W, kH, kW, self.shift_amount, K, tile
        )
        return out
