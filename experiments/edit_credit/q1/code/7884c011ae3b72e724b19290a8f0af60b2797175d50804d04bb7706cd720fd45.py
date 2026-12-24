import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(X, Out,
                        H, W, kH, kW, sh,
                        NH, NW,
                        BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    col = pid % NW          # output column index (top-left of patch)
    row = pid // NW         # output row index
    N = NH * NW
    c = row // N            # channel
    base = row % N
    r = base // NW
    cc = base % NW
    # rolled coordinates of the patch top-left (roll by +sh => shift forward)
    si = (r - sh) % H
    sj = (cc - sh) % W
    for k in tl.range(0, kH * kW):
        ki = k // kW
        kj = k % kW
        ii = si + ki
        jj = sj + kj
        inb = (ii >= 0) & (ii < H) & (jj >= 0) & (jj < W)
        val = tl.load(X + ((c * H + ii) * W + jj).to(tl.int64), mask=inb, other=0.0)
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
        out = torch.empty((N, C * kH * kW, NH * NW), device=x.device, dtype=x.dtype)
        grid = (NH * NW * (kH * kW),)
        _roll_unfold_kernel[grid](x, out, H, W, kH, kW, self.shift_amount, NH, NW, BLOCK=1)
        return out
