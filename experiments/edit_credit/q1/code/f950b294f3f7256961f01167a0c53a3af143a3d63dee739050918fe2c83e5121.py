import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_tanh_kernel(X, OUT, H, W, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nrow = H * W
    b = pid // nrow
    rem = pid % nrow
    h = rem // W
    # row of W elements; roll dim3 by +2 => src_w = (w - 2) % W, w varies per element
    w = tl.arange(0, BLOCK_SIZE)
    mask = w < W
    src_h = (h - 1) % H
    src_w = (w - 2) % W
    xptr = X + (b * H + src_h) * W + src_w
    x = tl.load(xptr, mask=mask)
    e = tl.exp(-2.0 * x)
    y = (1.0 - e) / (1.0 + e)
    optr = OUT + (b * H + h) * W + w
    tl.store(optr, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        # treat (b, c) as combined leading index
        _roll_tanh_kernel[(B * C * H,)](
            x, out, H, W, BLOCK_SIZE=triton.next_power_of_2(W)
        )
        return out
