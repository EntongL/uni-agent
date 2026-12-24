import torch
import torch.nn as nn
import triton
import triton.language as tl


# One program per (batch, channel) row.  The row lives along dim=1 (the
# contiguous last axis of a contiguous 4D tensor).  A single program walks the
# row with a running scalar accumulator (deterministic, no cross-program
# dependence, no tl.cumsum), applies LeakyReLU to each prefix sum, and stores
# the result.  W is a constexpr so the scalar loop is fully unrolled at compile
# time into straight-line code.
@triton.jit
def _cumsum_leakyrelu_kernel(
    x_ptr,
    out_ptr,
    C,
    H,
    W: tl.constexpr,
    slope,
):
    pid = tl.program_id(0)
    b = pid // (C * H)
    rem = pid % (C * H)
    c = rem // H
    h = rem % H

    base = ((b * C + c) * H + h) * W
    acc = 0.0
    for i in tl.static_range(W):
        v = tl.load(x_ptr + base + i)
        acc = acc + v
        y = tl.where(acc >= 0.0, acc, slope * acc)
        tl.store(out_ptr + base + i, y)


class ModelNew(nn.Module):
    def __init__(self, input_channels, leaky_relu_slope):
        super().__init__()
        self.input_channels = input_channels
        self.leaky_relu_slope = leaky_relu_slope

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        grid = (B * C * H,)
        _cumsum_leakyrelu_kernel[grid](
            x, out, C, H, W, self.leaky_relu_slope,
        )
        # The reference returns a list of per-row (dim-1) tensors; mirror that
        # structure.  Each row is the cumsum+LeakyReLU result computed in Triton.
        return [out[b, c, h, :] for b in range(B) for c in range(C) for h in range(H)]
