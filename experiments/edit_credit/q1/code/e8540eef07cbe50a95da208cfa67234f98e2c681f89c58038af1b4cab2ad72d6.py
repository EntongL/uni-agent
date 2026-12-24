import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(X, Out, H, W, kH, kW, sh, NH, NW, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = H * W
    valid = offs < total
    i = offs // W
    j = offs % W
    # rolled coordinates of the patch top-left (roll +sh => shift forward)
    si = i - sh
    sj = j - sh
    si = tl.where(si < 0, si + H, si)
    sj = tl.where(sj < 0, sj + W, sj)
    base = si * W + sj
    val = tl.load(X + base.to(tl.int64), mask=valid, other=0.0)
    # scatter to the 9 unfold destinations; out[n, c*9+k, r*NW+cc]
    # for k=0..8 with ki=k//kW, kj=k%kW, r=si-ki, cc=sj-kj
    for k in tl.static_range(0, 9):
        ki = k // kW
        kj = k % kW
        r = si - ki
        cc = sj - kj
        ok = valid & (r >= 0) & (r < NH) & (cc >= 0) & (cc < NW)
        idx = ((k * NH * NW + r * NW + cc).to(tl.int64))
        tl.store(Out + idx, tl.where(ok, val, 0.0), mask=ok)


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
        x = x.reshape(N * C, H, W).contiguous()
        out = torch.empty((N * C, kH * kW, NH * NW), device=x.device, dtype=x.dtype)
        _roll_unfold_kernel[(triton.cdiv(H * W, 256),)](
            x, out, H, W, kH, kW, self.shift_amount, NH, NW, BLOCK=256)
        return out.reshape(N, C * kH * kW, NH * NW)
