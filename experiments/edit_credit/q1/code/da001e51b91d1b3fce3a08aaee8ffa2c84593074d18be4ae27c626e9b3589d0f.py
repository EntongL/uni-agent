import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_tanh_relu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C, H, W, OH, OW, K, OF,
    stride_n, stride_c, stride_h, stride_w,
    BLOCK_N: tl.constexpr,
    BLOCK_OF: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    pid = tl.program_id(0)
    hw_per_of = OH * OW
    of_idx = pid // hw_per_of
    hw_idx = pid % hw_per_of
    oh = hw_idx // OW
    ow = hw_idx % OW

    of_off = of_idx * BLOCK_OF + tl.arange(0, BLOCK_OF)
    of_mask = of_off < OF

    # output spatial block
    hw_off = tl.arange(0, BLOCK_HW)
    # map linear hw index to (oh, ow) within this program's single (oh,ow)
    # We process one (oh,ow) per program, so BLOCK_HW=1 effectively.
    # Instead, loop over n and c.

    acc = tl.zeros((BLOCK_OF,), dtype=tl.float32)
    for n in range(0, N):
        for c in range(0, C):
            for kh in range(0, K):
                for kw in range(0, K):
                    ih = oh + kh - (K // 2)
                    iw = ow + kw - (K // 2)
                    if (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W):
                        xv = tl.load(x_ptr + n * stride_n + c * stride_c
                                     + ih * stride_h + iw * stride_w)
                        wv = tl.load(w_ptr + of_off * (C * K * K)
                                     + c * (K * K) + kh * K + kw,
                                     mask=of_mask, other=0.0)
                        acc += xv * wv
    bias = tl.load(b_ptr + of_off, mask=of_mask, other=0.0)
    result = acc + bias
    result = tl.math.tanh(result)
    result = tl.maximum(result, 0.0)
    tl.store(out_ptr + n * (OF * OH * OW) + of_off * (OH * OW) + hw_idx,
             result, mask=of_mask)


@triton.jit
def _conv2d_tanh_relu_kernel_v2(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C, H, W, OH, OW, K, OF,
    BLOCK_N: tl.constexpr,
    BLOCK_OF: tl.constexpr,
):
    pid = tl.program_id(0)
    # grid: (N * OF) / BLOCK_OF programs, each handles BLOCK_OF filters for one n
    n = pid // (OF // BLOCK_OF)
    of_block = pid % (OF // BLOCK_OF)
    of_off = of_block * BLOCK_OF + tl.arange(0, BLOCK_OF)
    of_mask = of_off < OF

    for oh in range(0, OH):
        for ow in range(0, OW):
            acc = tl.zeros((BLOCK_OF,), dtype=tl.float32)
            for c in range(0, C):
                for kh in range(0, K):
                    for kw in range(0, K):
                        ih = oh + kh - (K // 2)
                        iw = ow + kw - (K // 2)
                        if (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W):
                            xv = tl.load(x_ptr + n * (C * H * W)
                                         + c * (H * W) + ih * W + iw)
                            wv = tl.load(w_ptr + of_off * (C * K * K)
                                         + c * (K * K) + kh * K + kw,
                                         mask=of_mask, other=0.0)
                            acc += xv * wv
            bias = tl.load(b_ptr + of_off, mask=of_mask, other=0.0)
            result = acc + bias
            result = tl.math.tanh(result)
            result = tl.maximum(result, 0.0)
            tl.store(out_ptr + n * (OF * OH * OW) + of_off * (OH * OW) + oh * OW + ow,
                     result, mask=of_mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, kernel_size, num_filters):
        super().__init__()
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.num_filters = num_filters
        self.conv = nn.Conv2d(input_channels, num_filters, kernel_size)

    def forward(self, x):
        weight = self.conv.weight
        bias = self.conv.bias
        N, C, H, W = x.shape
        K = self.kernel_size
        OF = self.num_filters
        OH = H  # padding = K//2, stride=1
        OW = W

        out = torch.empty((N, OF, OH, OW), device=x.device, dtype=torch.float32)

        BLOCK_OF = 32
        grid = (N * (OF // BLOCK_OF),)
        _conv2d_tanh_relu_kernel_v2[grid](
            x, weight, bias, out,
            N, C, H, W, OH, OW, K, OF,
            BLOCK_N=1,
            BLOCK_OF=BLOCK_OF,
        )
        return out.to(x.dtype)
