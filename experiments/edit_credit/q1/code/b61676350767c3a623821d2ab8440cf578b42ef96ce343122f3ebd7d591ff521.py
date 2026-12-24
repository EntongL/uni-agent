import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_tanh_relu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C, H, W, OH, OW, K, OF,
    BLOCK_OF: tl.constexpr,
):
    pid = tl.program_id(0)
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
                        ih = oh + kh
                        iw = ow + kw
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
        OH = H - K + 1
        OW = W - K + 1

        out = torch.empty((N, OF, OH, OW), device=x.device, dtype=torch.float32)

        BLOCK_OF = 32
        grid = (N * (OF // BLOCK_OF),)
        _conv2d_tanh_relu_kernel[grid](
            x, weight, bias, out,
            N, C, H, W, OH, OW, K, OF,
            BLOCK_OF=BLOCK_OF,
        )
        return out.to(x.dtype)
