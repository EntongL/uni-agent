import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_leaky_pad_bias_kernel(
    X, W, B, Out,
    N, C, H, Wd,
    K, Hout, Wout,
    KH, KW,
    PH, PW,
    NSLOPE,
    BLOCK: tl.constexpr,
    C_: tl.constexpr,
    KH_: tl.constexpr,
    KW_: tl.constexpr,
):
    # Each program handles one output row (n, k, oh) and loops over ow in tiles.
    pid = tl.program_id(0)
    n = pid // (K * Hout)
    r = pid % (K * Hout)
    k = r // Hout
    oh = r % Hout

    ow = tl.arange(0, BLOCK)
    ow_mask = ow < Wout
    iw = tl.arange(0, KW_)                  # [KW]
    ic = tl.arange(0, C_)                   # [C]
    ih = oh - PH + tl.arange(0, KH_)        # [KH]

    # gather X[n, ic, ih, ow + iw - PW] -> shape (BLOCK, KH, KW, C)
    col = ow[:, None, None] + iw[None, None, :]      # [BLOCK,1,KW]
    x_ptrs = (
        X + n * C * H * Wd
        + ih[None, :, None, None] * Wd
        + col[:, :, :, None]
        + ic[None, None, None, :] * H * Wd
    )
    x_mask = (
        (ih[None, :, None, None] >= 0) & (ih[None, :, None, None] < H)
        & (col[:, :, :, None] >= 0) & (col[:, :, :, None] < Wd)
        & (ic[None, None, None, :] >= 0)
    )
    x = tl.load(x_ptrs, mask=x_mask, other=0.0)      # (BLOCK, KH, KW, C)

    # weight w[kh, kw, ic] -> shape (KH, KW, C); build C axis innermost
    w_ptrs = W + k * KH * KW * C + ic[None, None, :] * C + iw[None, :, :]
    w = tl.load(w_ptrs)                               # (KH, KW, C)

    # acc = sum over kh, kw, ic -> (BLOCK,)
    acc = tl.sum(x[:, :, :, :, None] * w[None, :, :, :], axis=1)  # over kh -> (BLOCK,KW,C)
    acc = tl.sum(acc, axis=1)                            # over kw -> (BLOCK,C)
    acc = tl.sum(acc, axis=1)                            # over ic -> (BLOCK,)

    # conv bias (length K)
    cb = tl.load(B + k)
    y = acc + cb

    # leaky relu
    y = tl.where(y < 0.0, y * NSLOPE, y)

    # store to padded output: out_w = ow + 1
    out_w = ow + 1
    out_ptrs = (
        Out + n * K * (Hout + 2) * (Wout + 2)
        + k * (Hout + 2) * (Wout + 2)
        + (oh + 1) * (Wout + 2)
        + out_w
    )
    tl.store(out_ptrs, y, mask=ow_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding, bias_shape, negative_slope):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = tuple(kernel_size)
        self.padding = tuple(padding)
        self.bias_shape = bias_shape
        self.negative_slope = negative_slope
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        N, C, H, Wd = x.shape
        K = self.out_channels
        KH, KW = self.kernel_size
        PH, PW = self.padding
        Hout = H + 2 * PH - KH + 1
        Wout = Wd + 2 * PW - KW + 1

        weight = self.conv.weight  # (K, C, KH, KW)
        conv_bias = self.conv.bias  # (K,)

        out = torch.empty(
            (N, K, Hout + 2, Wout + 2), device=x.device, dtype=x.dtype
        )

        grid = (N * K * Hout,)
        _conv2d_leaky_pad_bias_kernel[grid](
            x, weight, conv_bias, out,
            N, C, H, Wd,
            K, Hout, Wout,
            KH, KW,
            PH, PW,
            self.negative_slope,
            BLOCK=128,
            C_=C,
            KH_=KH,
            KW_=KW,
            num_warps=4,
        )

        # add per-channel bias
        out += self.bias
        return out
