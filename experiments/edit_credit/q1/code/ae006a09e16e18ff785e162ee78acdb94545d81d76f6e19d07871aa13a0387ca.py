import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(X, Y, W, BLOCK_W: tl.constexpr):
    # x is (B, H, W) contiguous. Operator: exp(softmax(x, dim=1)).
    # Each program handles one (b, h) row; the W elements are contiguous.
    row = tl.program_id(0)          # b * H + h  (total B*H rows)
    base = row * W
    offs = tl.arange(0, BLOCK_W)
    ptr = base + offs

    x = tl.load(X + ptr)
    x_max = tl.max(x, 0)
    e = tl.exp(x - x_max)
    s = tl.sum(e, 0)
    sm = e / s
    y = tl.exp(sm)
    tl.store(Y + ptr, y)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        y = torch.empty_like(x)
        _softmax_exp_kernel[(B * H,)](x, y, W, BLOCK_W=W)
        return y
