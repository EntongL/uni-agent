import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kernel(x_ptr, out_ptr, B, H, W, C: tl.constexpr, K: tl.constexpr):
    # Each program handles one (b, h, w) spatial position. It loads the C
    # channel values for that position, selects the K largest, applies
    # hardswish, and stores them.
    pid = tl.program_id(0)
    w = pid % W
    hw = pid // W
    h = hw % H
    b = hw // H

    base = b * C * H * W + h * W + w
    offs = tl.arange(0, C)
    mask = offs < C
    vals = tl.load(x_ptr + base + offs * H * W, mask=mask, other=float("-inf")).to(tl.float32)

    for j in tl.static_range(K):
        m = tl.max(vals)
        idx = tl.argmax(vals, axis=0)
        # hardswish: x * relu6(x + 3) / 6, piecewise:
        #   x < 0 -> 0 ; 0 <= x <= 3 -> x*(x+3)/6 ; x > 3 -> x
        m = tl.where(m < 0.0, 0.0, tl.where(m <= 3.0, m * (m + 3.0) / 6.0, m))
        tl.store(out_ptr + (pid * K + j), m)
        vals = tl.where(offs == idx, float("-inf"), vals)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.num_channels = num_channels
        self.topk_k = topk_k

    def forward(self, x):
        B, C, H, W = x.shape
        K = self.topk_k
        out = torch.empty((B, H, W, K), device=x.device, dtype=x.dtype)
        _kernel[(B * H * W,)](x, out, B, H, W, C, K)
        return out.permute(0, 3, 1, 2)
