import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avg_pool2d_kernel(
    x_ptr, pool_ptr,
    N, C, H, W,
    OH, OW,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    # one program per (n, c, oh, ow)
    n = pid // (C * OH * OW)
    rem = pid % (C * OH * OW)
    c = rem // (OH * OW)
    rem2 = rem % (OH * OW)
    oh = rem2 // OW
    ow = rem2 % OW

    h_start = (oh * H) // OH
    h_end = ((oh + 1) * H) // OH
    w_start = (ow * W) // OW
    w_end = ((ow + 1) * W) // OW

    h_range = h_end - h_start
    w_range = w_end - w_start

    h_offsets = tl.arange(0, BLOCK_H)
    w_offsets = tl.arange(0, BLOCK_W)
    mask = (h_offsets < h_range)[:, None] & (w_offsets < w_range)[None, :]

    base = x_ptr + (n * C + c) * H * W + h_start * W + w_start
    block = tl.load(base + h_offsets[:, None] * W + w_offsets[None, :],
                    mask=mask, other=0.0)
    total = tl.sum(block.to(tl.float64))
    count = tl.sum(mask.to(tl.float64))
    pooled = (total / count).to(tl.float32)

    tl.store(pool_ptr + (n * C + c) * OH * OW + oh * OW + ow, pooled)


@triton.jit
def _conv2d_kernel(
    pool_ptr, w_ptr, out_ptr,
    N, C, OH, OW,
    C_out, H_out, W_out,
    KH: tl.constexpr, KW: tl.constexpr,
    SH: tl.constexpr, SW: tl.constexpr,
    PH: tl.constexpr, PW: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // (C_out * H_out * W_out)
    rem = pid % (C_out * H_out * W_out)
    co = rem // (H_out * W_out)
    rem2 = rem % (H_out * W_out)
    oh = rem2 // W_out
    ow = rem2 % W_out

    h_in = oh * SH - PH
    w_in = ow * SW - PW

    acc = tl.zeros((), dtype=tl.float64)
    for ci in range(C):
        for kh in range(KH):
            for kw in range(KW):
                ph = h_in + kh
                pw = w_in + kw
                if (ph >= 0) & (ph < OH) & (pw >= 0) & (pw < OW):
                    pooled_val = tl.load(pool_ptr + (n * C + ci) * OH * OW + ph * OW + pw)
                    w_val = tl.load(w_ptr + (co * C + ci) * KH * KW + kh * KW + kw)
                    acc += pooled_val.to(tl.float64) * w_val.to(tl.float64)

    tl.store(out_ptr + (n * C_out + co) * H_out * W_out + oh * W_out + ow, acc.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        if isinstance(kernel_size, (tuple, list)):
            self.kh, self.kw = kernel_size
        else:
            self.kh = self.kw = kernel_size
        if isinstance(stride, (tuple, list)):
            self.sh, self.sw = stride
        else:
            self.sh = self.sw = stride
        if isinstance(padding, (tuple, list)):
            self.ph, self.pw = padding
        else:
            self.ph = self.pw = padding
        self.bias = bias
        self.pool_kernel = kernel_size
        self.conv = nn.Conv2d(in_channels, out_channels, (self.kh, self.kw),
                              stride=(self.sh, self.sw),
                              padding=(self.ph, self.pw), bias=bias)

    def forward(self, x):
        N, C, H, W = x.shape
        if isinstance(self.pool_kernel, (tuple, list)):
            OH, OW = self.pool_kernel
        else:
            OH = OW = self.pool_kernel

        H_out = (OH + 2 * self.ph - self.kh) // self.sh + 1
        W_out = (OW + 2 * self.pw - self.kw) // self.sw + 1

        block_h = (H + OH - 1) // OH
        block_w = (W + OW - 1) // OW
        bh = 1
        while bh < block_h:
            bh *= 2
        bw = 1
        while bw < block_w:
            bw *= 2

        pool = torch.empty(N, C, OH, OW, device=x.device, dtype=x.dtype)
        pool_grid = (N * C * OH * OW,)
        _adaptive_avg_pool2d_kernel[pool_grid](
            x, pool,
            N, C, H, W,
            OH, OW,
            BLOCK_H=bh, BLOCK_W=bw,
        )

        out = torch.empty(N, self.out_channels, H_out, W_out, device=x.device, dtype=x.dtype)
        conv_grid = (N * self.out_channels * H_out * W_out,)
        _conv2d_kernel[conv_grid](
            pool, self.conv.weight, out,
            N, C, OH, OW,
            self.out_channels, H_out, W_out,
            KH=self.kh, KW=self.kw,
            SH=self.sh, SW=self.sw,
            PH=self.ph, PW=self.pw,
        )
        return out
