import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, tl.sqrt(x), mask=mask)


@triton.jit
def _conv2d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch, in_channels, out_channels, height, width,
    kernel_size, stride, padding, dilation,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    # Each program handles one (batch, out_channel) and a tile of the output spatial dims.
    pid = tl.program_id(0)
    out_h = height
    out_w = width
    # grid: batch * out_channels * (out_h / BLOCK_H) * (out_w / BLOCK_W)
    tiles_w = out_w // BLOCK_W
    tiles_h = out_h // BLOCK_H
    per_batch = out_channels * tiles_h * tiles_w
    b_idx = pid // per_batch
    rem = pid % per_batch
    oc = rem // (tiles_h * tiles_w)
    rem2 = rem % (tiles_h * tiles_w)
    oh_tile = rem2 // tiles_w
    ow_tile = rem2 % tiles_w

    oh0 = oh_tile * BLOCK_H
    ow0 = ow_tile * BLOCK_W

    oh = oh0 + tl.arange(0, BLOCK_H)
    ow = ow0 + tl.arange(0, BLOCK_W)

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)

    for ic in range(0, in_channels):
        for kh in range(0, kernel_size):
            for kw in range(0, kernel_size):
                ih = oh * stride + (kh * dilation) - padding
                iw = ow * stride + (kw * dilation) - padding
                # weight for this (oc, ic, kh, kw)
                w_val = tl.load(w_ptr + oc * in_channels * kernel_size * kernel_size
                                + ic * kernel_size * kernel_size
                                + kh * kernel_size + kw)
                # input tile
                in_mask = (ih >= 0) & (ih < height) & (iw >= 0) & (iw < width)
                x_tile = tl.load(x_ptr + b_idx * in_channels * height * width
                                 + ic * height * width
                                 + ih * width + iw, mask=in_mask, other=0.0)
                acc += x_tile * w_val

    # add bias
    bias = tl.load(b_ptr + oc)
    acc += bias

    out_mask = (oh < out_h) & (ow < out_w)
    tl.store(out_ptr + b_idx * out_channels * out_h * out_w
             + oc * out_h * out_w
             + oh * out_w + ow, acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias = bias
        self.weight = torch.randn(out_channels, in_channels, kernel_size, kernel_size) * 0.05
        self.bias_param = torch.zeros(out_channels)

    def forward(self, x):
        x = x.contiguous()
        batch, in_channels, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding
        dilation = self.dilation

        sqrt_x = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid_sqrt = (triton.cdiv(n_elements, BLOCK),)
        _sqrt_kernel[grid_sqrt](x, sqrt_x, n_elements, BLOCK=BLOCK)

        out_h = (height + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
        out_w = (width + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
        out = torch.empty(batch, out_channels, out_h, out_w, device=x.device, dtype=torch.float32)

        BLOCK_H = 8
        BLOCK_W = 8
        tiles_h = out_h // BLOCK_H
        tiles_w = out_w // BLOCK_W
        grid = (batch * out_channels * tiles_h * tiles_w,)
        _conv2d_kernel[grid](
            sqrt_x, self.weight, self.bias_param, out,
            batch, in_channels, out_channels, height, width,
            kernel_size, stride, padding, dilation,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
