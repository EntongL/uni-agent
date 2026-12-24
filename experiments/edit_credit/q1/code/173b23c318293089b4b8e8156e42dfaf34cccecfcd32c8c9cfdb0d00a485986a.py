import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_im2col_kernel(
    input_ptr, weight_ptr, out_ptr,
    batch_size, in_channels, out_channels, in_h, in_w,
    out_h, out_w,
    stride, padding, kernel_size,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    # grid over (batch, out_h, out_w, out_channels // BLOCK_M)
    oc_per_block = tl.cdiv(out_channels, BLOCK_M)
    spatial = out_h * out_w
    # layout: pid = ((b * out_h + oh) * out_w + ow) * oc_per_block + oc_block
    oc_block = pid % oc_per_block
    rem = pid // oc_per_block
    ow = rem % out_w
    rem2 = rem // out_w
    oh = rem2 % out_h
    b = rem2 // out_h

    oc_start = oc_block * BLOCK_M
    oc_idx = oc_start + tl.arange(0, BLOCK_M)
    oc_mask = oc_idx < out_channels

    # accumulate over in_channels * kh * kw
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for ic in range(in_channels):
        for kh in range(kernel_size):
            for kw in range(kernel_size):
                ih = oh * stride + kh - padding
                iw = ow * stride + kw - padding
                # bounds for input
                in_mask = (ih >= 0) & (ih < in_h) & (iw >= 0) & (iw < in_w)
                # input value at [b, ic, ih, iw]
                in_val = tl.load(
                    input_ptr + (b * in_channels + ic) * in_h * in_w + ih * in_w + iw,
                    mask=in_mask, other=0.0,
                )
                # weight at [oc, ic, kh, kw]
                w_val = tl.load(
                    weight_ptr + (oc_idx * in_channels + ic) * kernel_size * kernel_size + kh * kernel_size + kw,
                    mask=oc_mask, other=0.0,
                )
                acc += in_val * w_val
    tl.store(out_ptr + (b * out_channels + oc_idx) * out_h * out_w + oh * out_w + ow,
             acc, mask=oc_mask)


@triton.jit
def _relu_kernel(x_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(x_ptr + offs, tl.maximum(x, 0.0), mask=mask)


@triton.jit
def _clamp_kernel(x_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(x_ptr + offs, tl.minimum(x, 0.5), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, layer_config):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.num_layers = layer_config[0]
        # weights: first conv [out, in, k, k], rest [out, out, k, k]
        self.register_buffer('w0', torch.randn(out_channels, in_channels, kernel_size, kernel_size, dtype=torch.float32))
        self.register_buffer('w_rest', torch.randn(num_layers, out_channels, out_channels, kernel_size, kernel_size, dtype=torch.float32) if num_layers else torch.empty(0))

    def _conv2d(self, x, weight, in_channels, out_channels, in_h, in_w, out_h, out_w, stride, padding, kernel_size):
        out = torch.empty(x.shape[0], out_channels, out_h, out_w, device=x.device, dtype=torch.float32)
        BLOCK_M = 16
        grid = (x.shape[0] * out_h * out_w * (out_channels // BLOCK_M),)
        _conv2d_im2col_kernel[grid](
            x, weight, out,
            x.shape[0], in_channels, out_channels, in_h, in_w,
            out_h, out_w,
            stride, padding, kernel_size,
            BLOCK_M=BLOCK_M, BLOCK_K=16,
            num_warps=4,
        )
        return out

    def forward(self, x):
        x = x.to(torch.float32)
        k = self.kernel_size
        p = self.padding
        s = self.stride
        # first conv
        in_h, in_w = x.shape[2], x.shape[3]
        out_h = (in_h + 2 * p - k) // s + 1
        out_w = (in_w + 2 * p - k) // s + 1
        x = self._conv2d(x, self.w0, self.in_channels, self.out_channels, in_h, in_w, out_h, out_w, s, p, k)
        n = x.numel()
        _relu_kernel[(n // 4096 + 1,)](x, n, BLOCK=4096)
        # remaining convs (stride 1)
        for i in range(self.num_layers):
            w = self.w_rest[i]
            in_h, in_w = x.shape[2], x.shape[3]
            out_h = in_h + 2 * p - k + 1
            out_w = in_w + 2 * p - k + 1
            x = self._conv2d(x, w, self.out_channels, self.out_channels, in_h, in_w, out_h, out_w, 1, p, k)
            n = x.numel()
            _relu_kernel[(n // 4096 + 1,)](x, n, BLOCK=4096)
        # final clamp to 0.5
        n = x.numel()
        _clamp_kernel[(n // 4096 + 1,)](x, n, BLOCK=4096)
        return x
