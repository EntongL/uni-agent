import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, R, H, W, sh, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid // W
    j = pid % W
    # torch.roll(+sh): R[i, j] = X[i - sh, j - sh]
    si = i - sh
    sj = j - sh
    if si < 0:
        si = si + H
    if sj < 0:
        sj = sj + W
    src = (i * W + j).to(tl.int64)
    dst = (si * W + sj).to(tl.int64)
    tl.store(R + src, tl.load(X + dst))


@triton.jit
def _unfold_kernel(R, Out, H, W, kH, kW, NH, NW, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    col = pid % NW
    row = pid // NW
    N = NH * NW
    c = row // N
    base = row % N
    r = base // NW
    cc = base % NW
    for k in tl.range(0, kH * kW):
        ki = k // kW
        kj = k % kW
        ii = r + ki
        jj = cc + kj
        inb = (ii < H) & (jj < W)
        val = tl.load(R + ((c * H + ii) * W + jj).to(tl.int64), mask=inb, other=0.0)
        out_idx = ((c * (kH * kW) + k) * N + base).to(tl.int64)
        tl.store(Out + out_idx, val)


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
        N, C, H, W = x.shape
        kH, kW = self.kernel_size
        NH = H - kH + 1
        NW = W - kW + 1
        x = x.contiguous()
        R = torch.empty_like(x)
        _roll_kernel[(H * W,)](x, R, H, W, self.shift_amount, BLOCK=1)
        out = torch.empty((N, C * kH * kW, NH * NW), device=x.device, dtype=x.dtype)
        _unfold_kernel[(NH * NW * (kH * kW),)](R, out, H, W, kH, kW, NH, NW, BLOCK=1)
        return out
