import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logconv_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, H, W, C_in, C_out, KH, KW, pad_h, pad_w,
    HAS_BIAS: tl.constexpr,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    n = tl.program_id(0)
    co = tl.program_id(1)
    # x layout: [N, C_in, H, W]  (contiguous)
    # w layout: [C_out, C_in, KH, KW]
    # out layout: [N, C_out, H, W]
    for h0 in tl.range(0, H, BLOCK_H):
        for w0 in tl.range(0, W, BLOCK_W):
            h_idx = h0 + tl.arange(0, BLOCK_H)
            w_idx = w0 + tl.arange(0, BLOCK_W)
            acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
            for ci in tl.range(0, C_in):
                for kh in tl.range(0, KH):
                    for kw in tl.range(0, KW):
                        ih = h_idx + kh - pad_h
                        iw = w_idx + kw - pad_w
                        mask = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
                        base = (n * C_in + ci) * H * W
                        xv = tl.load(x_ptr + base + ih * W + iw, mask=mask, other=0.0)
                        logxv = tl.log(xv + 1e-6)
                        wv = tl.load(w_ptr + (co * C_in + ci) * KH * KW + kh * KW + kw)
                        acc += logxv * wv
            if HAS_BIAS:
                acc += tl.load(b_ptr + co)
            oidx = (n * C_out + co) * H * W
            tl.store(out_ptr + oidx + h_idx * W + w_idx, acc,
                     mask=(h_idx < H) & (w_idx < W))


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size,
                                stride=stride, padding=padding, bias=bias)

    def forward(self, x):
        x = x.contiguous()
        n, c_in, h, w = x.shape
        c_out = self.conv2d.out_channels
        kh, kw = self.conv2d.kernel_size
        pad_h, pad_w = self.conv2d.padding
        out = torch.empty((n, c_out, h, w), device=x.device, dtype=torch.float32)
        grid = (n, c_out)
        _logconv_kernel[grid](
            x, self.conv2d.weight, self.conv2d.bias, out,
            n, h, w, c_in, c_out, kh, kw, pad_h, pad_w,
            HAS_BIAS=self.conv2d.bias is not None,
            BLOCK_H=16, BLOCK_W=32,
        )
        return out
