import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_pool_tril_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C, H, W, OH, OW,
    K,
    stride_h: tl.constexpr, stride_w: tl.constexpr,
    pad_h: tl.constexpr, pad_w: tl.constexpr,
    kh: tl.constexpr, kw: tl.constexpr,
):
    n = tl.program_id(0)
    k = tl.program_id(1)

    # conv output for this (n, k) over all spatial positions
    conv_sum = tl.zeros((OH, OW), dtype=x_ptr.dtype.element_ty)
    for oh in range(0, OH):
        for ow in range(0, OW):
            acc = tl.zeros((), dtype=x_ptr.dtype.element_ty)
            for c in range(0, C):
                for i in range(0, kh):
                    for j in range(0, kw):
                        ih = oh * stride_h + i - pad_h
                        iw = ow * stride_w + j - pad_w
                        if (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W):
                            xv = tl.load(x_ptr + ((n * C + c) * H + ih) * W + iw)
                            wv = tl.load(w_ptr + k * C * kh * kw + c * kh * kw + i * kw + j)
                            acc += xv * wv
            bias = tl.load(b_ptr + k)
            conv_sum = tl.where((tl.arange(0, OH) == oh)[:, None] & (tl.arange(0, OW) == ow)[None, :],
                                acc + bias, conv_sum)

    # adaptive avg pool to (1,1)
    pooled = tl.sum(conv_sum) / (OH * OW)

    # flatten -> [N, K]; lower_triangle(diagonal=0): keep k <= n
    result = tl.where(k <= n, pooled, 0.0)
    tl.store(out_ptr + n * K + k, result)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                              stride=stride, padding=padding)

    def forward(self, x):
        weight = self.conv.weight
        bias = self.conv.bias
        N, C, H, W = x.shape
        K = self.out_channels
        kh = kw = self.kernel_size
        sh = sw = self.stride
        ph = pw = self.padding
        OH = (H + 2 * ph - kh) // sh + 1
        OW = (W + 2 * pw - kw) // sw + 1

        out = torch.empty((N, K), device=x.device, dtype=x.dtype)
        grid = (N, K)
        _conv_pool_tril_kernel[grid](
            x, weight, bias, out,
            N, C, H, W, OH, OW, K,
            stride_h=sh, stride_w=sw,
            pad_h=ph, pad_w=pw,
            kh=kh, kw=kw,
            num_warps=4,
        )
        return out
