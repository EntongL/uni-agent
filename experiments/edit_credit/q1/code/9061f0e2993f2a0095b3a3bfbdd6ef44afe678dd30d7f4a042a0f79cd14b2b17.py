import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_clamp_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    B, C_in, H, W, C_out, H_out, W_out,
    stride_h, stride_w, pad_h, pad_w, dil_h, dil_w,
    HAS_BIAS: tl.constexpr,
    NTW: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    KH: tl.constexpr, KW: tl.constexpr,
    S_H: tl.constexpr, S_W: tl.constexpr,
    P_H: tl.constexpr, P_W: tl.constexpr,
    D_H: tl.constexpr, D_W: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_b = tl.program_id(1)

    tw = pid_s % NTW
    th = pid_s // NTW

    oh_base = th * BLOCK_M
    ow_base = tw * BLOCK_N

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    oh = oh_base + offs_m
    ow = ow_base + offs_n

    mask_m = oh < H_out
    mask_n = ow < W_out
    mask2d = mask_m[:, None] & mask_n[None, :]

    b_idx = pid_b

    for oc_idx in range(C_out):
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
        for ic in range(C_in):
            for kh in tl.static_range(KH):
                for kw in tl.static_range(KW):
                    ih = oh * S_H - P_H + kh * D_H
                    iw = ow * S_W - P_W + kw * D_W
                    wval = tl.load(w_ptr + oc_idx * C_in * KH * KW + ic * KH * KW + kh * KW + kw)
                    ih_ok = (ih >= 0) & (ih < H)
                    iw_ok = (iw >= 0) & (iw < W)
                    m2 = (ih_ok & mask_m)[:, None] & (iw_ok & mask_n)[None, :]
                    xoff = b_idx * C_in * H * W + ic * H * W + ih[:, None] * W + iw[None, :]
                    xv = tl.load(x_ptr + xoff, mask=m2, other=0.0)
                    acc += wval * xv
        if HAS_BIAS:
            bval = tl.load(bias_ptr + oc_idx)
            acc += bval
        acc = tl.maximum(acc, 0.0)
        acc = tl.minimum(acc, 1.0)
        ooff = b_idx * C_out * H_out * W_out + oc_idx * H_out * W_out + oh[:, None] * W_out + ow[None, :]
        tl.store(out_ptr + ooff, acc, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.has_bias = bias
        self.conv2d = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias
        )

    def forward(self, x):
        B, C_in, H, W = x.shape
        C_out = self.out_channels
        if isinstance(self.kernel_size, tuple):
            KH, KW = self.kernel_size
        else:
            KH = KW = self.kernel_size
        if isinstance(self.stride, tuple):
            sh, sw = self.stride
        else:
            sh = sw = self.stride
        if isinstance(self.padding, tuple):
            ph, pw = self.padding
        else:
            ph = pw = self.padding
        if isinstance(self.dilation, tuple):
            dh, dw = self.dilation
        else:
            dh = dw = self.dilation

        H_out = (H + 2 * ph - dh * (KH - 1) - 1) // sh + 1
        W_out = (W + 2 * pw - dw * (KW - 1) - 1) // sw + 1

        out = torch.empty((B, C_out, H_out, W_out), device=x.device, dtype=x.dtype)

        BLOCK_M = 32
        BLOCK_N = 32
        ntiles_h = triton.cdiv(H_out, BLOCK_M)
        ntiles_w = triton.cdiv(W_out, BLOCK_N)
        SPATIAL_TILES = ntiles_h * ntiles_w

        grid = (SPATIAL_TILES, B)

        w = self.conv2d.weight
        b = self.conv2d.bias if self.has_bias else w

        _conv2d_clamp_kernel[grid](
            x, w, b, out,
            B, C_in, H, W, C_out, H_out, W_out,
            sh, sw, ph, pw, dh, dw,
            HAS_BIAS=self.has_bias,
            NTW=ntiles_w,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            KH=KH, KW=KW,
            S_H=sh, S_W=sw,
            P_H=ph, P_W=pw,
            D_H=dh, D_W=dw,
        )
        return out
