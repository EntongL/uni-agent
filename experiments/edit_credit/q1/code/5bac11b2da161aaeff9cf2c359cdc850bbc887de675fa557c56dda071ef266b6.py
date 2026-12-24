import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_softplus_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C, H, W,
    CO, KH, KW,
    stride_h, stride_w,
    pad_h, pad_w,
    dil_h, dil_w,
    out_h, out_w,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    tile_per_batch = tl.cdiv(out_h * out_w, BLOCK)
    batch = pid // tile_per_batch
    rem = pid % tile_per_batch
    tile0 = rem * BLOCK

    flat = tile0 + tl.arange(0, BLOCK)
    oy = (flat // out_w).to(tl.int32)
    ox = (flat % out_w).to(tl.int32)
    valid = flat < (out_h * out_w)

    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for c in range(0, C):
        for ky in range(0, KH):
            for kx in range(0, KW):
                iy = oy * stride_h - pad_h + ky * dil_h
                ix = ox * stride_w - pad_w + kx * dil_w
                m = valid & (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
                xp = x_ptr + batch * C * H * W + c * H * W + iy * W + ix
                xv = tl.load(xp, mask=m, other=0.0).to(tl.float32)
                wv = tl.load(w_ptr + CO * C * KH * KW + c * KH * KW + ky * KW + kx).to(tl.float32)
                acc += xv * wv

    bias = tl.load(b_ptr + CO).to(tl.float32)
    acc = acc + bias

    acc = tl.log(1.0 + tl.exp(acc))

    out = tl.where(valid, acc, 0.0)
    op = out_ptr + batch * CO * out_h * out_w + CO * out_h * out_w + flat
    tl.store(op, out.to(out_ptr.dtype.element_ty), mask=valid)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.weight = torch.randn(out_channels, in_channels, kernel_size, kernel_size)
        self.bias = torch.randn(out_channels)

    def forward(self, x):
        N, C, H, W = x.shape
        CO = self.out_channels
        KH = self.kernel_size
        KW = self.kernel_size
        sh = self.stride
        sw = self.stride
        ph = self.padding
        pw = self.padding
        dh = self.dilation
        dw = self.dilation
        out_h = (H + 2 * ph - dh * (KH - 1) - 1) // sh + 1
        out_w = (W + 2 * pw - dw * (KW - 1) - 1) // sw + 1

        out = torch.empty(N, CO, out_h, out_w, device=x.device, dtype=x.dtype)

        weight = self.weight.to(device=x.device, dtype=x.dtype)
        bias = self.bias.to(device=x.device, dtype=x.dtype)

        BLOCK = 256
        grid = (N * CO * triton.cdiv(out_h * out_w, BLOCK),)
        _conv2d_softplus_kernel[grid](
            x, weight, bias, out,
            N, C, H, W,
            CO, KH, KW,
            sh, sw,
            ph, pw,
            dh, dw,
            out_h, out_w,
            BLOCK=BLOCK,
        )
        return out
