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
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    tile_per_batch = tl.cdiv(out_h, BLOCK_H) * tl.cdiv(out_w, BLOCK_W)
    batch = pid // tile_per_batch
    rem = pid % tile_per_batch
    rows = tl.cdiv(out_h, BLOCK_H)
    ty = rem // rows
    tx = rem % rows

    oy = ty * BLOCK_H + tl.arange(0, BLOCK_H)
    ox = tx * BLOCK_W + tl.arange(0, BLOCK_W)
    oy = oy.to(tl.int32)
    ox = ox.to(tl.int32)

    ky = tl.arange(0, KH)
    kx = tl.arange(0, KW)
    ky = ky.to(tl.int32)
    kx = kx.to(tl.int32)

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
    for c in range(0, C):
        iy = oy[:, None] * stride_h - pad_h + ky[None, :] * dil_h
        ix = ox[None, :] * stride_w - pad_w + kx[None, :] * dil_w
        x_base = x_ptr + batch * C * H * W + c * H * W
        xp = x_base + iy[:, :, None, None] * W + ix[None, None, :, :]
        m = (iy[:, :, None, None] >= 0) & (iy[:, :, None, None] < H) & \
            (ix[None, None, :, :] >= 0) & (ix[None, None, :, :] < W)
        xv = tl.load(xp, mask=m, other=0.0).to(tl.float32)
        w_base = w_ptr + CO * C * KH * KW + c * KH * KW
        wv = tl.load(w_base + ky[:, None] * KW + kx[None, :]).to(tl.float32)
        acc += tl.sum(xv * wv[None, None, :, :], axis=2)

    bias = tl.load(b_ptr + CO).to(tl.float32)
    acc = acc + bias

    acc = tl.log(1.0 + tl.exp(acc))

    valid = (oy[:, None] < out_h) & (ox[None, :] < out_w)
    out = tl.where(valid, acc, 0.0)
    op = out_ptr + batch * CO * out_h * out_w + CO * out_h * out_w + oy[:, None] * out_w + ox[None, :]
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

        BLOCK_H = 8
        BLOCK_W = 8
        rows = triton.cdiv(out_h, BLOCK_H)
        cols = triton.cdiv(out_w, BLOCK_W)
        grid = (N * rows * cols,)
        _conv2d_softplus_kernel[grid](
            x, self.weight, self.bias, out,
            N, C, H, W,
            CO, KH, KW,
            sh, sw,
            ph, pw,
            dh, dw,
            out_h, out_w,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
