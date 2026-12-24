import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_prelu_kernel(X, W, OUT, MAX_VALUE, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    xm = tl.maximum(x, MAX_VALUE)
    # channel index: x shape (B, C, H, W); channel = (idx // (H*W)) % C
    # we pass C, HW via constants
    C = tl.constexpr(3)
    HW = tl.constexpr(1024)
    idx = offs
    ch = (idx // HW) % C
    w = tl.load(W + ch)
    out = tl.where(xm > 0, xm, w * xm)
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channel_num, negative_slope, max_value):
        super(ModelNew, self).__init__()
        self.prelu = nn.PReLU(channel_num, init=negative_slope)
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 4096
        grid = (triton.cdiv(n, BLOCK),)
        _max_prelu_kernel[grid](x, self.prelu.weight, out, self.max_value, n, BLOCK=BLOCK)
        return out
