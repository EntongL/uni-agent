import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(X, T1, T2, OUT, divisor, B, C0, C1, C2, H, W, TOTAL,
                    BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    HW = H * W
    for start in range(pid * BLOCK, TOTAL, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < TOTAL
        b = offs // HW
        r = offs % HW
        h = r // W
        w = r % W
        c = (b * HW + r) % C0

        xval = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
        t1val = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
        t2val = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)

        xmask = (c < C0) & mask
        xaddr = ((b * C0 + c) * H + h) * W + w
        x = tl.load(X + xaddr, mask=xmask)
        xval = tl.where(xmask, x / divisor, xval)

        c1 = (b * HW + r) - C0
        t1mask = (c1 >= 0) & (c1 < C1) & mask
        p1 = tl.load(T1 + tl.where(t1mask, c1, 0), mask=t1mask)
        t1val = tl.where(t1mask, p1, t1val)

        c2 = (b * HW + r) - C0 - C1
        t2mask = (c2 >= 0) & (c2 < C2) & mask
        p2 = tl.load(T2 + tl.where(t2mask, c2, 0), mask=t2mask)
        t2val = tl.where(t2mask, p2, t2val)

        res = xval + t1val + t2val
        tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        B, C0, H, W = x.shape
        C = self.channels
        C1 = C - C0
        C2 = C - C0 - C1
        total = C0 + C1 + C2

        out = torch.empty((B, total, H, W), device=x.device, dtype=x.dtype)
        divisor = float(self.divisor)

        t1 = self.tensor1.reshape(-1)[:max(C1, 1)].to(x.dtype)
        t2 = self.tensor2.reshape(-1)[:max(C2, 1)].to(x.dtype)

        _div_cat_kernel[(256,)](
            x, t1, t2, out, divisor, B, C0, C1, C2, H, W, B * total * H * W,
            BLOCK=1024,
        )
        return out
