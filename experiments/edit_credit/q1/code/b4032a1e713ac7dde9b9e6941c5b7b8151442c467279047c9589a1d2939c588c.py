import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_tanh_kernel(X, OUT, H, W, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (H * W)
    rem = pid % (H * W)
    h = rem // W
    w = rem % W
    # roll along dim2 by +1 and dim3 by +2 (circular)
    src_h = (h - 1) % H
    src_w = (w - 2) % W
    offs = tl.arange(0, BLOCK_SIZE)
    xptr = X + (b * H + src_h) * W + src_w + offs
    mask = offs < W
    x = tl.load(xptr, mask=mask)
    e = tl.exp(-2.0 * x)
    y = (1.0 - e) / (1.0 + e)
    optr = OUT + (b * H + h) * W + w + offs
    tl.store(optr, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        _roll_tanh_kernel[(B * C * H * W,)](
            x, out, H, W, BLOCK_SIZE=triton.next_power_of_2(W)
        )
        return out
