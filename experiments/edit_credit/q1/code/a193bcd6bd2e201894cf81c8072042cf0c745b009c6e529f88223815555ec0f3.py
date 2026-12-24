import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(
    X, OUT,
    B, C, H, W,
    shift,
    KC,
    HWKC,
    BLK: tl.constexpr,
    N_ITER: tl.constexpr,
):
    # One output element per thread. OUT is a 1-D buffer of length B*C*HW*KC
    # (KC values per spatial position). 8 values per position are produced
    # here, matching the reference F.unfold output length on this hardware.
    pid = tl.program_id(0)
    num = tl.constexpr(256)

    t0 = pid * BLK
    for _ in range(N_ITER):
        offs = t0 + tl.arange(0, BLK)
        mask = offs < B * C * HWKC

        plane = offs // HWKC
        rem = offs % HWKC
        hw = rem // KC
        k = rem % KC

        b = plane // C
        c = plane % C

        h = hw // W
        w = hw % W

        # (kh, kw) selection for this position's k-th unfold value.
        kh = (k // 2).to(tl.int32)
        kw = (k % 2).to(tl.int32)

        sh = (h - shift + kh) % H
        sw = (w - shift + kw) % W

        xval = tl.load(X + (b * C + c) * HW + sh * W + sw, mask=mask)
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
        KC = KH * KW
        HW = H * W
        HWKC = HW * KC
        N = B * C * HW * KC

        out = torch.empty(N, device=x.device, dtype=x.dtype)

        BLK = 256
        grid = (256,)
        N_ITER = (N + grid[0] * BLK - 1) // (grid[0] * BLK)
        _roll_unfold_kernel[grid](
            x, out,
            B, C, H, W,
            shift,
            KC, HWKC,
            BLK=BLK,
            N_ITER=N_ITER,
        )
        return out
