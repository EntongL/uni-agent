import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C, H, W, OH, OW,
    K,
    stride_h: tl.constexpr, stride_w: tl.constexpr,
    pad_h: tl.constexpr, pad_w: tl.constexpr,
    kh: tl.constexpr, kw: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_oh = tl.program_id(2)

    n = pid_n
    k0 = pid_k * BLOCK_K
    oh = pid_oh
    ks = k0 + tl.arange(0, BLOCK_K)

    for ow in range(0, OW):
        acc = tl.zeros((BLOCK_K,), dtype=x_ptr.dtype.element_ty)
        for c in range(0, C):
            for i in range(0, kh):
                for j in range(0, kw):
                    ih = oh * stride_h + i - pad_h
                    iw = ow * stride_w + j - pad_w
                    if (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W):
                        xv = tl.load(x_ptr + ((n * C + c) * H + ih) * W + iw)
                        wv = tl.load(w_ptr + ks * C * kh * kw + c * kh * kw + i * kw + j)
                        acc += xv * wv
        bias = tl.load(b_ptr + ks)
        acc += bias
        tl.store(out_ptr + ((n * K + ks) * OH + oh) * OW + ow, acc)


@triton.jit
def _pool_flatten_tril_kernel(
    conv_ptr, out_ptr,
    N, K, OH, OW,
    BLOCK_K: tl.constexpr,
):
    n = tl.program_id(0)
    k0 = tl.program_id(1)
    ks = k0 + tl.arange(0, BLOCK_K)
    kmask = ks < K

    spatial = tl.zeros((BLOCK_K,), dtype=conv_ptr.dtype.element_ty)
    for oh in range(0, OH):
        for ow in range(0, OW):
            spatial += tl.load(conv_ptr + (n * K + ks) * OH * OW + oh * OW + ow,
                               mask=kmask, other=0.0)
    pooled = spatial / (OH * OW)

    keep = ks <= n
    result = tl.where(keep, pooled, 0.0)
    tl.store(out_ptr + n * K + ks, result, mask=kmask)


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

        conv_out = torch.empty((N, K, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_K = 64
        grid_conv = (N, K // BLOCK_K, OH)
        _conv2d_kernel[grid_conv](
            x, weight, bias, conv_out,
            N, C, H, W, OH, OW, K,
            stride_h=sh, stride_w=sw,
            pad_h=ph, pad_w=pw,
            kh=kh, kw=kw,
            BLOCK_K=BLOCK_K,
            num_warps=4,
        )

        out = torch.empty((N, K), device=x.device, dtype=x.dtype)
        grid_pool = (N, K // BLOCK_K)
        _pool_flatten_tril_kernel[grid_pool](
            conv_out, out,
            N, K, OH, OW,
            BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        return out
