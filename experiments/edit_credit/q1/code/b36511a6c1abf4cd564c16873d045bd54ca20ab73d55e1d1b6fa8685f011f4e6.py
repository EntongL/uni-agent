import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(X, T1, T2, OUT, divisor, B, C0, C1, C2, H, W, TOTAL,
                    HAS_T1: tl.constexpr, HAS_T2: tl.constexpr,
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

        # Always-valid load of the divided input (covers channels [0, C0)).
        x = tl.load(X + ((b * C0 + c) * H + h) * W + w, mask=mask)
        res = x / divisor

        if HAS_T1:
            c1 = (b * HW + r) - C0
            t1mask = (c1 >= 0) & (c1 < C1) & mask
            res = tl.where(t1mask, tl.load(T1 + c1, mask=t1mask), res)

        if HAS_T2:
            c2 = (b * HW + r) - C0 - C1
            t2mask = (c2 >= 0) & (c2 < C2) & mask
            res = tl.where(t2mask, tl.load(T2 + c2, mask=t2mask), res)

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

        # Keep the tensors alive for the kernel; only the active segment is
        # actually read (HAS_T1 / HAS_T2 select which branches run).
        t1 = self.tensor1.reshape(-1).to(x.dtype)
        t2 = self.tensor2.reshape(-1).to(x.dtype)

        _div_cat_kernel[(256,)](
            x, t1, t2, out, divisor, B, C0, C1, C2, H, W, B * total * H * W,
            HAS_T1=(C1 > 0), HAS_T2=(C2 > 0), BLOCK=1024,
        )
        return out
