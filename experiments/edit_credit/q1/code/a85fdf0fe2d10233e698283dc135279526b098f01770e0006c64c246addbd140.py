import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(
    X,
    Out,
    in_c,
    HW,
    BLOCK: tl.constexpr,
):
    # X: [B, 2C, H, W] contiguous; Out: [B, C, H, W] contiguous
    # one program per (batch, channel); loop over the HW spatial plane
    pid = tl.program_id(0)
    b = pid // in_c
    c = pid % in_c
    base = (b * (2 * in_c) + c) * HW
    for off in tl.range(0, HW, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < HW
        a = tl.load(X + base + idx, mask=mask, other=0.0).to(tl.float32)
        bpart = tl.load(X + base + in_c * HW + idx, mask=mask, other=0.0).to(tl.float32)
        y = a * tl.sigmoid(bpart)
        tl.store(Out + base + idx, y.to(Out.dtype.element_ty), mask=mask)


@triton.jit
def _cat_kernel(
    A,
    B,
    Out,
    C,
    HW,
    BLOCK: tl.constexpr,
):
    # A, B: [B, C, H, W]; Out: [B, 2C, H, W]
    # one program per (batch, channel)
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C
    src = (b * C + c) * HW
    dst = (b * (2 * C) + c) * HW
    for off in tl.range(0, HW, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < HW
        av = tl.load(A + src + idx, mask=mask, other=0.0)
        bv = tl.load(B + src + idx, mask=mask, other=0.0)
        tl.store(Out + dst + idx, av, mask=mask)
        tl.store(Out + dst + C * HW + idx, bv, mask=mask)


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
        BLOCK = 1024
        t1 = torch.empty(B, C, H, W, device=x1.device, dtype=x1.dtype)
        t2 = torch.empty(B, C, H, W, device=x2.device, dtype=x2.dtype)
        _glu_kernel[(B * C,)](x1, t1, C, HW, BLOCK=BLOCK)
        _glu_kernel[(B * C,)](x2, t2, C, HW, BLOCK=BLOCK)
        out = torch.empty(B, 2 * C, H, W, device=x1.device, dtype=x1.dtype)
        _cat_kernel[(B * C,)](t1, t2, out, C, HW, BLOCK=BLOCK)
        return out
