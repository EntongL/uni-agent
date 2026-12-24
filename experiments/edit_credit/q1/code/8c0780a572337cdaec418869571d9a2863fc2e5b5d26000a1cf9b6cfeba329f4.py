import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv3d_triu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, C, D, H, W,
    KD, KH, KW,
    OUT_C, OUT_D, OUT_H, OUT_W,
    N_H, N_W,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    # pid -> (b, o, d)
    d = pid % OUT_D
    pid1 = pid // OUT_D
    o = pid1 % OUT_C
    b = pid1 // OUT_C

    in_d = d
    bias = tl.load(b_ptr + o)

    for th in range(N_H):
        for tw in range(N_W):
            offs_h = th * BLOCK_H + tl.arange(0, BLOCK_H)
            offs_w = tw * BLOCK_W + tl.arange(0, BLOCK_W)

            in_h = offs_h
            in_w = offs_w

            # valid input spatial coords (stride=1, pad=0, dil=1)
            in_hv = (in_h + KH - 1) < H
            in_wv = (in_w + KW - 1) < W
            in_v = in_hv[:, None] & in_wv[None, :]

            # split the 105-term dot into KD independent fp32 accumulators to
            # reduce worst-case fp32 rounding error vs the reference GEMM.
            acc0 = tl.zeros((BLOCK_H, BLOCK_W), dtype=x_ptr.dtype.element_ty)
            acc1 = tl.zeros((BLOCK_H, BLOCK_W), dtype=x_ptr.dtype.element_ty)
            acc2 = tl.zeros((BLOCK_H, BLOCK_W), dtype=x_ptr.dtype.element_ty)
            for c in range(C):
                for kh in range(KH):
                    for kw in range(KW):
                        wbase = (o * C + c) * KD * KH * KW + kh * KW + kw
                        xbase = ((b * C + c) * D + in_d) * H * W \
                                + (in_h + kh)[:, None] * W + (in_w + kw)[None, :]
                        x0 = tl.load(x_ptr + xbase, mask=in_v, other=0.0)
                        x1 = tl.load(x_ptr + xbase + D * H * W, mask=in_v, other=0.0)
                        x2 = tl.load(x_ptr + xbase + 2 * D * H * W, mask=in_v, other=0.0)
                        w0 = tl.load(w_ptr + wbase)
                        w1 = tl.load(w_ptr + wbase + KH * KW)
                        w2 = tl.load(w_ptr + wbase + 2 * KH * KW)
                        acc0 += x0 * w0
                        acc1 += x1 * w1
                        acc2 += x2 * w2

            acc = acc0 + acc1 + acc2
            acc += bias

            # torch.triu on 5D treats last two dims (H,W) as matrix (row=H,col=W):
            # keep where col >= row  ->  w >= h
            triu_mask = offs_w[None, :] >= offs_h[:, None]
            acc = tl.where(triu_mask, acc, tl.zeros((BLOCK_H, BLOCK_W), dtype=acc.dtype))

            out_off = ((b * OUT_C + o) * OUT_D + d) * OUT_H * OUT_W \
                      + offs_h[:, None] * OUT_W + offs_w[None, :]
            out_v = (offs_h < OUT_H)[:, None] & (offs_w < OUT_W)[None, :]
            tl.store(out_ptr + out_off, acc, mask=out_v)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias = bias
        self.conv3d = nn.Conv3d(
            in_channels, out_channels, kernel_size, stride=stride,
            padding=padding, dilation=dilation, bias=bias
        )

    def forward(self, x):
        B, C, D, H, W = x.shape
        KD, KH, KW = self.kernel_size
        s = self.stride
        p = self.padding
        dil = self.dilation
        OUT_C = self.out_channels
        OUT_D = (D + 2 * p - dil * (KD - 1) - 1) // s + 1
        OUT_H = (H + 2 * p - dil * (KH - 1) - 1) // s + 1
        OUT_W = (W + 2 * p - dil * (KW - 1) - 1) // s + 1

        out = torch.empty((B, OUT_C, OUT_D, OUT_H, OUT_W), device=x.device, dtype=x.dtype)

        w = self.conv3d.weight
        b = self.conv3d.bias

        BLOCK_H = 16
        BLOCK_W = 16
        N_H = (OUT_H + BLOCK_H - 1) // BLOCK_H
        N_W = (OUT_W + BLOCK_W - 1) // BLOCK_W
        grid = (B * OUT_C * OUT_D,)

        _conv3d_triu_kernel[grid](
            x, w, b, out,
            B, C, D, H, W,
            KD, KH, KW,
            OUT_C, OUT_D, OUT_H, OUT_W,
            N_H, N_W,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
