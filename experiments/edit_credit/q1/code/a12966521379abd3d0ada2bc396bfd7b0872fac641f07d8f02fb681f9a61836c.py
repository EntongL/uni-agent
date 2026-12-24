import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(X, Out, B, C, H, W, shift, KH, KW, BLOCK_N: tl.constexpr):
    b = tl.program_id(1)
    n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    valid = n < (H * W)
    r = n // W
    c = n % W
    sr = (r - shift) % H
    sc = (c - shift) % W
    for ch in range(C):
        for i in range(KH):
            for j in range(KW):
                rr = (sr + i) % H
                cc = (sc + j) % W
                val = tl.load(X + b * C * H * W + ch * H * W + rr * W + cc, mask=valid, other=0.0)
                tl.store(Out + ((b * C + ch) * KH + i) * KW * H * W + j * H * W + n, val, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, shift_amount=2, batch_size=16, input_channels=3,
                 kernel_size=(3, 3), height=64, width=64):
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
        if not isinstance(shift, int):
            shift = int(shift)
        KH, KW = (int(v) for v in self.kernel_size)
        out = torch.empty((B, C * KH * KW, H * W), device=x.device, dtype=x.dtype)
        BLOCK_N = 16
        _roll_unfold_kernel[(triton.cdiv(H * W, BLOCK_N), B)](
            x, out, B, C, H, W, shift, KH, KW, BLOCK_N=BLOCK_N)
        return out
