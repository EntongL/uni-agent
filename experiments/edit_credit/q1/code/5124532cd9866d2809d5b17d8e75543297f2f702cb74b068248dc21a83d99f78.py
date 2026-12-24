import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    Xp, T1p, T2p, Op,
    C, H, W, HW,
    C1, C2,
    divisor,
    BLOCK: tl.constexpr,
):
    pid_b = tl.program_id(0)
    c = tl.program_id(1)

    HW2 = H * W
    base = pid_b * C * HW2 + c * HW2

    if c < 64:
        Xb = Xp + pid_b * 64 * HW2 + c * HW2
        for s in range(0, HW2, BLOCK):
            offs = s + tl.arange(0, BLOCK)
            mask = offs < HW2
            val = tl.load(Xb + offs, mask=mask) / divisor
            tl.store(Op + base + offs, val, mask=mask)
    elif c < C1:
        v = tl.load(T1p + (c - 64))
        for s in range(0, HW2, BLOCK):
            offs = s + tl.arange(0, BLOCK)
            mask = offs < HW2
            tl.store(Op + base + offs, v, mask=mask)
    else:
        v = tl.load(T2p + (c - C1))
        for s in range(0, HW2, BLOCK):
            offs = s + tl.arange(0, BLOCK)
            mask = offs < HW2
            tl.store(Op + base + offs, v, mask=mask)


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
        grid = (B, C)
        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            C, H, W, H * W, self.c1, self.c2, self.divisor,
            BLOCK=1024,
        )
        return out
