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
    TOTAL,
    BLOCK: tl.constexpr,
    CH: tl.constexpr,
    C_: tl.constexpr,
    KH_: tl.constexpr,
    KW_: tl.constexpr,
):
    # Fixed grid of 256 programs; each loops over output rows (n, k, oh).
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for row in range(pid, TOTAL, nprog):
        n = row // (K * Hout)
        r = row % (K * Hout)
        k = r // Hout
        oh = r % Hout

        ow = tl.arange(0, BLOCK)
        ow_mask = ow < Wout

        acc = tl.zeros([BLOCK], dtype=X.dtype.element_ty)
        for s in tl.static_range(KH_ * KW_ * C_ // CH):
            t = s * CH + tl.arange(0, CH)
            kh = t // (KW_ * C_)
            kw = (t // C_) % KW_
            ic = t % C_
            valid = (kh < KH) & (kw < KW) & (ic < C)

            # X gather: X[n, ic, oh - PH + kh, ow - PW + kw]
            ih = oh - PH + kh
            col = ow[:, None] - PW + kw[None, :]
            x_ptrs = (
                X + n * C * H * Wd
                + ic[None, :] * H * Wd
                + ih[None, :] * Wd
                + col
            )
            x_mask = valid[None, :] & (ih[None, :] >= 0) & (ih[None, :] < H) \
                & (col >= 0) & (col < Wd)
            x = tl.load(x_ptrs, mask=x_mask, other=0.0)     # (BLOCK, CH)

            # W gather: W[k, ic, kh, kw]
            w = tl.load(W + k * C * KH * KW + ic * KH * KW + kh * KW + kw,
                        mask=valid, other=0.0)              # (CH,)

            acc += tl.sum(x * w[None, :], axis=1)           # (BLOCK,)

        cb = tl.load(B + k)
        y = acc + cb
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

        def _pow2(v):
            p = 1
            while p < v:
                p <<= 1
            return p

        C_ = _pow2(C)
        KH_ = _pow2(KH)
        KW_ = _pow2(KW)
        T = KH_ * KW_ * C_

        # chunk the kernel-sum to bound per-iteration registers/UB
        CH = 16
        while T % CH != 0:
            CH <<= 1

        TOTAL = N * K * Hout
        grid = (256,)
        _conv2d_leaky_pad_bias_kernel[grid](
            x, weight, conv_bias, out,
            N, C, H, Wd,
            K, Hout, Wout,
            KH, KW,
            PH, PW,
            self.negative_slope,
            TOTAL,
            BLOCK=64,
            CH=CH,
            C_=C_,
            KH_=KH_,
            KW_=KW_,
            num_warps=4,
        )

        # add per-channel bias
        out += self.bias
        return out
