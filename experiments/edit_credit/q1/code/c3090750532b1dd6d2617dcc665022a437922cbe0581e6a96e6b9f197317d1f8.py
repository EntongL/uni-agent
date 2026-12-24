import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(X, Out,
                        B, C, H, W,
                        shift, kh, kw,
                        n_per_batch,
                        BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // n_per_batch
    local = pid - b * n_per_batch
    n = local * BLOCK_N + tl.arange(0, BLOCK_N)
    valid = n < (H * W)
    row = n // W
    col = n % W

    # rolled source coordinates (torch.roll semantics)
    sr = (row - shift) % H
    sc = (col - shift) % W

    HW = H * W
    for c in tl.static_range(C):
        for kh_i in tl.static_range(kh):
            for kw_i in tl.static_range(kw):
                r = (sr + kh_i) % H
                cc = (sc + kw_i) % W
                xptr = X + b * C * HW + c * HW + r * W + cc
                val = tl.load(xptr, mask=valid, other=0.0)
                out_idx = b * (C * kh * kw) * HW + (c * kh * kw + kh_i * kw + kw_i) * HW + n
                optr = Out + out_idx
                tl.store(optr, val, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, shift_amount, batch_size, input_channels, kernel_size, height, width):
        super().__init__()
        self.shift_amount = shift_amount
        self.batch_size = batch_size
        self.input_channels = input_channels
        self.kh = kernel_size[0]
        self.kw = kernel_size[1]
        self.height = height
        self.width = width

    def forward(self, x):
        B, C, H, W = x.shape
        shift = self.shift_amount
        kh = self.kh
        kw = self.kw
        L = H * W
        out = torch.empty((B, C * kh * kw, L), device=x.device, dtype=x.dtype)

        BLOCK_N = 32
        n_per_batch = (H * W + BLOCK_N - 1) // BLOCK_N
        grid = (B * n_per_batch,)

        _roll_unfold_kernel[grid](
            x, out,
            B, C, H, W,
            shift, kh, kw,
            n_per_batch,
            BLOCK_N=BLOCK_N,
        )
        return out
