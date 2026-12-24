import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, R, H, W, sh, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = H * W
    mask = offs < total
    i = offs // W
    j = offs % W
    si = i - sh
    sj = j - sh
    si = tl.where(si < 0, si + H, si)
    sj = tl.where(sj < 0, sj + W, sj)
    src = (offs % total).to(tl.int64)
    dst = (si * W + sj).to(tl.int64)
    tl.store(R + src, tl.load(X + dst, mask=mask), mask=mask)


@triton.jit
def _unfold_kernel(R, Out, H, W, kH, kW, N, NH, NW, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = N * NH * NW
    mask = offs < total
    col = offs % NW
    row = offs // NW
    c = row // (NH * NW)
    base = row % (NH * NW)
    r = base // NW
    cc = base % NW
    for ki in tl.range(0, kH):
        for kj in tl.range(0, kW):
            k = ki * kW + kj
            ii = r + ki
            jj = cc + kj
            inb = (ii < H) & (jj < W)
            val = tl.load(R + ((c * H + ii) * W + jj).to(tl.int64), mask=mask & inb, other=0.0)
            out_idx = ((c * (kH * kW) + k) * (NH * NW) + base).to(tl.int64)
            tl.store(Out + out_idx, val, mask=mask)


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
        _roll_kernel[(triton.cdiv(H * W, 256),)](x, R, H, W, self.shift_amount, BLOCK=256)
        out = torch.empty((N, C * kH * kW, NH * NW), device=x.device, dtype=x.dtype)
        _unfold_kernel[(triton.cdiv(N * NH * NW, 256),)](R, out, H, W, kH, kW, N, NH, NW, BLOCK=256)
        return out
