import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv2d_kernel(
    x_ptr, w_ptr, out_ptr,
    N, C_in, H_in, W_in,
    C_out, H_out, W_out,
    KH, KW,
    SH, SW,
    PH, PW,
):
    pid = tl.program_id(0)
    n = pid // (C_out * H_out * W_out)
    rem = pid % (C_out * H_out * W_out)
    co = rem // (H_out * W_out)
    rem2 = rem % (H_out * W_out)
    oh = rem2 // W_out
    ow = rem2 % W_out

    h_in = oh * SH - PH
    w_in = ow * SW - PW

    acc = tl.zeros((), dtype=tl.float32)
    for ci in range(C_in):
        for kh in range(KH):
            for kw in range(KW):
                h = h_in + kh
                w = w_in + kw
                if (h >= 0) & (h < H_in) & (w >= 0) & (w < W_in):
                    x_val = tl.load(x_ptr + (n * C_in + ci) * H_in * W_in + h * W_in + w)
                    w_val = tl.load(w_ptr + (co * C_in + ci) * KH * KW + kh * KW + kw)
                    acc += x_val * w_val
    tl.store(out_ptr + (n * C_out + co) * H_out * W_out + oh * W_out + ow, acc)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        if isinstance(kernel_size, (tuple, list)):
            self.kh, self.kw = kernel_size
        else:
            self.kh = self.kw = kernel_size
        if isinstance(stride, (tuple, list)):
            self.sh, self.sw = stride
        else:
            self.sh = self.sw = stride
        if isinstance(padding, (tuple, list)):
            self.ph, self.pw = padding
        else:
            self.ph = self.pw = padding
        self.bias = bias
        self.pool_kernel = kernel_size
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                              stride=stride, padding=padding, bias=bias)

    def forward(self, x):
        N, C, H, W = x.shape
        if isinstance(self.pool_kernel, (tuple, list)):
            OH, OW = self.pool_kernel
        else:
            OH = OW = self.pool_kernel

        # Use PyTorch for the pool to match reference exactly
        pooled = F.adaptive_avg_pool2d(x, (OH, OW))

        H_out = (OH + 2 * self.ph - self.kh) // self.sh + 1
        W_out = (OW + 2 * self.pw - self.kw) // self.sw + 1
        out = torch.empty(N, self.out_channels, H_out, W_out, device=x.device, dtype=x.dtype)
        grid_conv = (N * self.out_channels * H_out * W_out,)
        _conv2d_kernel[grid_conv](
            pooled, self.conv.weight, out,
            N, C, OH, OW,
            self.out_channels, H_out, W_out,
            self.kh, self.kw,
            self.sh, self.sw,
            self.ph, self.pw,
        )
        return out
