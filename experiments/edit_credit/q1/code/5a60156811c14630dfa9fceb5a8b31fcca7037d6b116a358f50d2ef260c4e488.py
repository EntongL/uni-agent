import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_leaky_kernel(
    x_ptr,
    w_ptr,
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
                wval = tl.load(w_ptr + oc * C_in * KH * KW + ic * KH * KW + kh * KW + kw).to(tl.float32)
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

    optr = out_ptr + (n * C_out + oc) * H_out * W_out + h0[:, None] * W_out + w0[None, :]
    tl.store(optr, acc.to(out_ptr.dtype.element_ty))


@triton.jit
def _pad_bias_kernel(
    y_ptr,
    bias_ptr,
    out_ptr,
    N, C_out, H_out, W_out,
    BLOCK: tl.constexpr,
):
    start = tl.program_id(0) * BLOCK
    nprog = tl.num_programs(0)
    total = N * C_out * H_out * W_out

    for base in range(start, total, nprog * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total

        w = offs % W_out
        tmp = offs // W_out
        h = tmp % H_out
        tmp2 = tmp // H_out
        oc = tmp2 % C_out
        b = tmp2 // C_out

        yval = tl.load(y_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        bval = tl.load(bias_ptr + oc, mask=mask, other=0.0).to(tl.float32)
        res = (yval + bval).to(out_ptr.dtype.element_ty)

        # ConstantPad1d (0,1): append one zero column -> width W_out + 1
        optr = out_ptr + ((b * C_out + oc) * H_out + h) * (W_out + 1) + w
        tl.store(optr, res, mask=mask)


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
        y = torch.empty((N, C_out, H_out, W_out), device=x.device, dtype=x.dtype)
        out = torch.empty((N, C_out, H_out, W_out + 1), device=x.device, dtype=x.dtype)

        BLOCK_H = 32
        BLOCK_W = 32
        grid = (N * C_out,)
        _conv_leaky_kernel[grid](
            x, w, y,
            N, C_in, C_out, H, W, H_out, W_out,
            KH, KW, self.pad_h, self.pad_w,
            self.negative_slope,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
            num_warps=8,
        )

        BLOCK = 1024
        _pad_bias_kernel[(256,)](
            y, self.bias, out,
            N, C_out, H_out, W_out,
            BLOCK=BLOCK,
            num_warps=8,
        )
        return out
