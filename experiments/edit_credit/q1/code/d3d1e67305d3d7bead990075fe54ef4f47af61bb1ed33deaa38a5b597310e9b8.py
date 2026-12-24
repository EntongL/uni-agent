import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(
    X, OUT,
    H, W,
    shift,
    HW,
    KC,
    KHC,
    KC1,
    KH, KW,
    BLK: tl.constexpr,
    N_ITER: tl.constexpr,
):
    # Replicates, per channel plane (B*C of them):
    #   y = torch.roll(x, (shift, shift), dims=(2, 3))
    #   y = F.unfold(y, (KH, KW))
    # and flattens to OUT[plane * HW*KC + hw*KC + kh*KW + kw].
    # OUT[plane, hw, kh, kw] = x[(hw_h - shift + kh) % H, (hw_w - shift + kw) % W]
    pid = tl.program_id(0)
    num = tl.constexpr(256)

    t0 = pid * BLK
    for _ in range(N_ITER):
        offs = t0 + tl.arange(0, BLK)
        mask = offs < HW * KC

        hw = offs // KC
        k = offs % KC
        kh = k // KW
        kw = k % KW

        h = hw // W
        w = hw % W
        sh = (h - shift + kh) % H
        sw = (w - shift + kw) % W

        xval = tl.load(X + sh * W + sw, mask=mask)
        tl.store(OUT + offs, xval, mask=mask)

        t0 += num * BLK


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
        shift = self.shift_amount
        KH, KW = self.kernel_size
        HW = H * W
        KC = KH * KW
        KHC = KH * C
        KC1 = (KW - 1) * C + 1

        out = torch.empty(B * C * HW * KC, device=x.device, dtype=x.dtype)

        BLK = 256
        grid = (256,)
        N_ITER = (HW * KC + grid[0] * BLK - 1) // (grid[0] * BLK)
        for b in range(B):
            xb = x[b]
            ob = out[b * C * HW * KC:]
            for c in range(C):
                _roll_unfold_kernel[grid](
                    xb[c], ob[c * HW * KC:],
                    H, W,
                    shift,
                    HW, KC, KHC, KC1,
                    KH, KW,
                    BLK=BLK,
                    N_ITER=N_ITER,
                )
        return out
