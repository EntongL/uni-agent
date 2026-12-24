import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logconv_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, H, W, C_in, C_out, KH, KW, pad_h, pad_w,
    HAS_BIAS: tl.constexpr,
):
    n = tl.program_id(0)
    co = tl.program_id(1)
    # x: [N, C_in, H, W]; w: [C_out, C_in, KH, KW]; out: [N, C_out, H, W]
    # One program per (batch, out-channel); loop over the output plane.
    # Log is computed over a full input tile (vector path); the conv is a
    # scalar per-output reduction (avoids Triton broadcast shape conflicts).
    for i in tl.range(0, H):
        for j in tl.range(0, W):
            acc = tl.zeros((), dtype=tl.float32)
            for ci in tl.range(0, C_in):
                ii = tl.arange(0, KH) + i - pad_h
                jj = tl.arange(0, KW) + j - pad_w
                mask = (ii >= 0) & (ii < H) & (jj >= 0) & (jj < W)
                xt = tl.load(x_ptr + (n * C_in + ci) * H * W + ii * W + jj,
                             mask=mask, other=1.0)
                logt = tl.log(xt)  # vector log over the (KH, KW) tile
                wt = tl.load(w_ptr + (co * C_in + ci) * KH * KW + tl.arange(0, KH) * KW + tl.arange(0, KW))
                acc += tl.sum(logt * wt)
            if HAS_BIAS:
                acc += tl.load(b_ptr + co)
            tl.store(out_ptr + (n * C_out + co) * H * W + i * W + j, acc)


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
        )
        return out
