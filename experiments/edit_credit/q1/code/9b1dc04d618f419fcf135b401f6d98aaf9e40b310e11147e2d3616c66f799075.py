import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(
    X,
    Out,
    dim,
    C2,
    HW,
    in_c,
    BLOCK: tl.constexpr,
):
    # X: [B, C2, H, W] contiguous; Out: [B, C, H, W] contiguous
    # each program handles a full (batch, height, width) plane across channels
    pid = tl.program_id(0)
    n_hw = tl.num_programs(0)
    for hw in range(pid, HW, n_hw):
        b = hw // W
        w = hw % W
        # channel tile
        for c0 in range(0, in_c, BLOCK):
            c = c0 + tl.arange(0, BLOCK)
            c_mask = c < in_c
            base = b * C2 * HW + w
            a = tl.load(X + base + c * HW, mask=c_mask, other=0.0)
            bpart = tl.load(X + base + (in_c + c) * HW, mask=c_mask, other=0.0)
            g = tl.sigmoid(bpart)
            y = a * g
            tl.store(Out + base + c * HW, y, mask=c_mask)


@triton.jit
def _cat_kernel(
    A,
    B,
    Out,
    dim,
    C,
    HW,
    BLOCK: tl.constexpr,
):
    # A, B: [B, C, H, W]; Out: [B, 2C, H, W]
    pid = tl.program_id(0)
    n_hw = tl.num_programs(0)
    for hw in range(pid, HW, n_hw):
        b = hw // W
        w = hw % W
        for c0 in range(0, C, BLOCK):
            c = c0 + tl.arange(0, BLOCK)
            c_mask = c < C
            src = b * C * HW + w
            av = tl.load(A + src + c * HW, mask=c_mask, other=0.0)
            bv = tl.load(B + src + c * HW, mask=c_mask, other=0.0)
            dst = b * (2 * C) * HW + w
            tl.store(Out + dst + c * HW, av, mask=c_mask)
            tl.store(Out + dst + (C + c) * HW, bv, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, dim):
        super().__init__()
        self.in_channels = in_channels
        self.dim = dim

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        B, C2, H, W = x1.shape
        C = self.in_channels
        HW = H * W
        grid = (256,)
        BLOCK = 64
        t1 = torch.empty(B, C, H, W, device=x1.device, dtype=x1.dtype)
        t2 = torch.empty(B, C, H, W, device=x2.device, dtype=x2.dtype)
        _glu_kernel[grid](x1, t1, self.dim, C2, HW, C, W=W, BLOCK=BLOCK)
        _glu_kernel[grid](x2, t2, self.dim, C2, HW, C, W=W, BLOCK=BLOCK)
        out = torch.empty(B, 2 * C, H, W, device=x1.device, dtype=x1.dtype)
        _cat_kernel[grid](t1, t2, out, self.dim, C, HW, W=W, BLOCK=BLOCK)
        return out
