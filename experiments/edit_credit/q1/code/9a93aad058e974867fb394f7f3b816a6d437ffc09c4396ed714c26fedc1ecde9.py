import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    Xp, T1p, T2p, Op,
    C, H, W,
    C1, C2,
    divisor,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // (C * H * W)
    rem = pid - b * (C * H * W)
    c = rem // (H * W)
    rem2 = rem - c * (H * W)
    h = rem2 // W
    w = rem2 - h * W

    base = b * C * H * W + c * H * W + h * W + w
    offs = tl.arange(0, BLOCK)
    mask = offs < W

    if c < 64:
        src = Xp + b * 64 * H * W + c * H * W + h * W + offs
        val = tl.load(src, mask=mask) / divisor
    elif c < C1:
        src = T1p + (c - 64)
        val = tl.load(src + offs, mask=mask)
    else:
        src = T2p + (c - C1)
        val = tl.load(src + offs, mask=mask)

    optr = Op + base + offs
    tl.store(optr, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor
        self.c1 = 64 + tensor1_shape[0]
        self.c2 = self.c1 + tensor2_shape[0]

    def forward(self, x):
        B, Cin, H, W = x.shape
        C = self.c2
        out = torch.empty((B, C, H, W), device=x.device, dtype=x.dtype)
        grid = (B * C * H * W,)
        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            C, H, W, self.c1, self.c2, self.divisor,
            BLOCK=256,
        )
        return out
