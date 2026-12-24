import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zero_pad_ln_kernel(X, LN_W, LN_B, Y,
                        C, H, W, Cin, Hin, Win,
                        PL, PT, PR, PB, eps,
                        BLOCK: tl.constexpr):
    c0 = tl.program_id(0)
    w0 = tl.program_id(1)
    bhw = tl.program_id(2)
    b = bhw // (H * W)
    rem = bhw - b * (H * W)
    h = rem // W
    w = rem - h * W

    ci = c0 + tl.arange(0, BLOCK)
    wi = w0 + tl.arange(0, BLOCK)

    ci_in = ci - PL
    wi_in = wi - PL
    valid = (ci_in >= 0) & (ci_in < Cin) & (wi_in >= 0) & (wi_in < Win)

    # 1D inner flat gather
    gflat = ((b * Cin + ci_in) * Hin + h) * Win + wi_in
    x = tl.load(X + gflat, mask=valid, other=0.0)

    # scalar mean / variance reduction over the C channels of this (b,h,w)
    xsum = tl.sum(tl.where(valid, x, 0.0))
    mean = xsum / Cin
    xd = tl.where(valid, x - mean, 0.0)
    xdsq = tl.sum(xd * xd)
    rstd = 1.0 / tl.sqrt(xdsq / Cin + eps)

    # LN over the C channels (padded positions are 0, so out = bias there)
    cmod = ci % C
    wt = tl.load(LN_W + cmod, mask=ci < C, other=0.0)
    bt = tl.load(LN_B + cmod, mask=ci < C, other=0.0)
    y = x * (wt * rstd)[None, :] + bt[None, :]

    # 1D output scatter
    sflat = ((b * C + ci) * H + h) * W + wi
    tl.store(Y + sflat, y, mask=valid & (ci < C) & (wi < W))


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.num_channels = num_channels
        self.padding = padding
        self.register_buffer("weight", torch.ones(num_channels, dtype=torch.float32))
        self.register_buffer("bias", torch.zeros(num_channels, dtype=torch.float32))
        self.eps = 1e-5

    def forward(self, x):
        b, cin, hin, win = x.shape
        PL, PT, PR, PB = self.padding
        C = self.num_channels + PL + PR
        H = hin + PT + PB
        W = win + PL + PR
        x = x.contiguous()
        y = torch.empty((b, C, H, W), device=x.device, dtype=x.dtype)
        B = triton.next_power_of_2(C)
        grid = (triton.cdiv(C, B), triton.cdiv(W, B), b * H * W)
        _zero_pad_ln_kernel[grid](
            x, self.weight, self.bias, y,
            C, H, W, cin, hin, win,
            PL, PT, PR, PB, self.eps,
            BLOCK=B,
        )
        return y
