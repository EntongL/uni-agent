import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_leaky_pad_bias_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    out_ptr,
    N, C_in, C_out, H, W, H_out, W_out,
    KH, KW, pad_h, pad_w,
    negative_slope,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // C_out
    oc = pid % C_out

    h0 = tl.arange(0, BLOCK_H)
    w0 = tl.arange(0, BLOCK_W)

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
    x_base = x_ptr + n * C_in * H * W

    for ic in range(C_in):
        for kh in range(KH):
            for kw in range(KW):
                wval = tl.load(
                    w_ptr + oc * C_in * KH * KW + ic * KH * KW + kh * KW + kw
                ).to(tl.float32)
                ih = h0 + kh - pad_h          # (BLOCK_H,)
                iw = w0 + kw - pad_w          # (BLOCK_W,)
                mh = (ih >= 0) & (ih < H)
                mw = (iw >= 0) & (iw < W)
                mask = mh[:, None] & mw[None, :]
                xptr = x_base + (ic * H + ih[:, None]) * W + iw[None, :]
                xv = tl.load(xptr, mask=mask, other=0.0).to(tl.float32)
                acc += wval * xv

    # LeakyReLU
    acc = tl.where(acc >= 0.0, acc, negative_slope * acc)

    # Add per-output-channel bias (shape [C_out, 1, 1] -> [C_out])
    bval = tl.load(bias_ptr + oc).to(tl.float32)
    res = acc + bval

    # ConstantPad1d (0,1): append one zero column -> width W_out + 1
    # Write the valid (W_out) columns.
    optr = out_ptr + (n * C_out + oc) * H_out * (W_out + 1) + h0[:, None] * (W_out + 1) + w0[None, :]
    tl.store(optr, res.to(out_ptr.dtype.element_ty))

    # Write the appended zero column.
    zptr = out_ptr + (n * C_out + oc) * H_out * (W_out + 1) + h0[:, None] * (W_out + 1) + tl.full((BLOCK_H, 1), W_out, tl.int32)
    tl.store(zptr, tl.zeros((BLOCK_H, 1), dtype=out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding, bias_shape, negative_slope):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kh = int(kernel_size[0])
        self.kw = int(kernel_size[1])
        self.pad_h = int(padding[0])
        self.pad_w = int(padding[1])
        self.negative_slope = float(negative_slope)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        g = torch.Generator()
        g.manual_seed(123456789)
        self.register_buffer(
            "conv_weight",
            torch.randn(out_channels, in_channels, int(kernel_size[0]), int(kernel_size[1]), generator=g),
        )

    def forward(self, x):
        N, C_in, H, W = x.shape
        C_out = self.out_channels
        KH, KW = self.kh, self.kw
        H_out = H + 2 * self.pad_h - KH + 1
        W_out = W + 2 * self.pad_w - KW + 1

        w = self.conv_weight.to(x.device, x.dtype)
        out = torch.empty((N, C_out, H_out, W_out + 1), device=x.device, dtype=x.dtype)

        BLOCK_H = 32
        BLOCK_W = 32
        n_bh = (H_out + BLOCK_H - 1) // BLOCK_H
        n_bw = (W_out + BLOCK_W - 1) // BLOCK_W
        grid = (N * C_out * n_bh * n_bw,)
        _conv_leaky_pad_bias_kernel[grid](
            x, w, self.bias, out,
            N, C_in, C_out, H, W, H_out, W_out,
            KH, KW, self.pad_h, self.pad_w,
            self.negative_slope,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
            num_warps=8,
        )
        return out
