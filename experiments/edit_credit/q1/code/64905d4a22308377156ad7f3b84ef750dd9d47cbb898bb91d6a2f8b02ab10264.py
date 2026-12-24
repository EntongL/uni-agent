import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_kernel(X, Y, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    tl.store(Y + offs, tl.log(x), mask=mask)


@triton.jit
def _conv2d_kernel(X, W, B, OUT,
                   N, IC, OC, H, Wd,
                   KH, KW, SH, SW, PH, PW,
                   HAS_BIAS: tl.constexpr,
                   BLOCK_N: tl.constexpr):
    # X: [N, IC, H, Wd]  (log of input)
    # W: [OC, IC, KH, KW]
    # OUT: [N, OC, H, Wd]
    pid = tl.program_id(0)
    # tile over (n, oh, ow); oc is the reduction-free output dim handled inside
    # We handle one (n, oh, ow) pixel and all OC outputs.
    # Layout: pid = ((oh * Wd) + ow) * N + n  -> grid = H * Wd * N
    n = pid % N
    rem = pid // N
    ow = rem % Wd
    oh = rem // Wd

    ic = tl.arange(0, 64)  # IC=3, padded
    ic_mask = ic < IC
    kh = tl.arange(0, 8)   # KH=3, padded
    kh_mask = kh < KH
    kw = tl.arange(0, 8)   # KW=5, padded
    kw_mask = kw < KW

    # gather input patch: for each (ic, kh, kw) the input value
    ih = oh * SH - PH + kh
    iw = ow * SW - PW + kw
    in_mask = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < Wd) & ic_mask & kh_mask & kw_mask
    # X index: ((n*IC + ic)*H + ih)*Wd + iw
    x_val = tl.load(X + ((n * IC + ic) * H + ih) * Wd + iw,
                    mask=in_mask, other=0.0)

    # W index: ((oc*IC + ic)*KH + kh)*KW + kw
    # accumulate over ic, kh, kw for each oc
    oc = tl.arange(0, BLOCK_N)
    oc_mask = oc < OC
    # w_val shape [BLOCK_N, 64, 8, 8] too big; loop over ic
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for ic_i in tl.range(0, IC):
        for kh_i in tl.range(0, KH):
            for kw_i in tl.range(0, KW):
                w_val = tl.load(W + ((oc * IC + ic_i) * KH + kh_i) * KW + kw_i,
                                mask=oc_mask, other=0.0)
                x_scalar = tl.load(X + ((n * IC + ic_i) * H + ih) * Wd + iw,
                                   mask=(ih >= 0) & (ih < H) & (iw >= 0) & (iw < Wd),
                                   other=0.0)
                acc += w_val * x_scalar

    if HAS_BIAS:
        bias = tl.load(B + oc, mask=oc_mask, other=0.0)
        acc += bias

    out_idx = ((n * OC + oc) * H + oh) * Wd + ow
    tl.store(OUT + out_idx, acc, mask=oc_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.has_bias = bias
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size,
                                stride=stride, padding=padding, bias=bias)

    def forward(self, x):
        x = x.contiguous()
        N, IC, H, Wd = x.shape
        OC = self.out_channels
        KH, KW = self.kernel_size
        SH = SW = self.stride
        PH, PW = self.padding

        log_x = torch.empty_like(x)
        n_elem = x.numel()
        block = 1024
        grid_log = (triton.cdiv(n_elem, block),)
        _log_kernel[grid_log](x, log_x, n_elem, BLOCK=block)

        out = torch.empty((N, OC, H, Wd), device=x.device, dtype=torch.float32)
        grid = (H * Wd * N,)
        _conv2d_kernel[grid](
            log_x, self.conv2d.weight, self.conv2d.bias, out,
            N, IC, OC, H, Wd, KH, KW, SH, SW, PH, PW,
            HAS_BIAS=self.has_bias, BLOCK_N=128,
        )
        return out
