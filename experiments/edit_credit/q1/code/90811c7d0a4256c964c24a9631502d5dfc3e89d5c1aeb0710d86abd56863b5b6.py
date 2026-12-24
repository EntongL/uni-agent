import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference: out[b, c, h, w] = LeakyReLU( sum_{c'<=c} x[b, c', h, w] )
# The cumsum is along dim=1 (size C).  Each (b, h, w) row is independent and
# depends only on the C values at that position across dim=1, so one Triton
# program per row loads the C values, computes the running cumsum, applies
# LeakyReLU, and stores.  C is a compile-time constant (tl.constexpr) so the
# loop is fully unrolled and the running sum is exact.
@triton.jit
def _cumsum_leakyrelu_kernel(
    x_ptr,
    out_ptr,
    B,
    C: tl.constexpr,
    H,
    W,
    slope,
):
    pid = tl.program_id(0)
    # pid enumerates (b, h, w) in row-major order over the flattened B*H*W rows.
    w = pid % W
    t = pid // W
    h = t % H
    b = t // H

    base = ((b * C + 0) * H + h) * W + w
    # stride between consecutive dim-1 (channel) elements at the same (b, h, w)
    c_stride = H * W

    acc = 0.0
    for c in tl.static_range(C):
        v = tl.load(x_ptr + base + c * c_stride)
        acc = acc + v
        y = tl.where(acc >= 0.0, acc, slope * acc)
        tl.store(out_ptr + base + c * c_stride, y)


class ModelNew(nn.Module):
    def __init__(self, input_channels, leaky_relu_slope):
        super().__init__()
        self.input_channels = input_channels
        self.leaky_relu_slope = leaky_relu_slope

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        _cumsum_leakyrelu_kernel[(B * H * W,)](
            x, out, B, C, H, W, self.leaky_relu_slope
        )
        return out
