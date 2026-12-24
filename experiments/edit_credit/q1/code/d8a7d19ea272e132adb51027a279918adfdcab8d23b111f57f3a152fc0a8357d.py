import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_nan_kernel(X, Y,
                    B, C, HW,
                    NEG_INF, POS_INF,
                    BLK: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * C * HW
    acc = tl.zeros((BLK,), dtype=X.dtype.element_ty)
    for c in range(C):
        for t0 in range(0, HW, BLK):
            offs = base + c * HW + t0 + tl.arange(0, BLK)
            mask = (t0 + tl.arange(0, BLK)) < HW
            v = tl.load(X + offs, mask=mask, other=0.0)
            v = tl.where(tl.isnan(v), 0.0, v)
            acc += v
    acc = tl.where(tl.isinf(acc) & (acc < 0), NEG_INF, acc)
    acc = tl.where(tl.isinf(acc) & (acc > 0), POS_INF, acc)
    acc = tl.where(tl.isnan(acc), 0.0, acc)
    for t0 in range(0, HW, BLK):
        out_offs = pid * HW + t0 + tl.arange(0, BLK)
        omask = (t0 + tl.arange(0, BLK)) < HW
        tl.store(Y + out_offs, acc, mask=omask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
        BLK = 256
        grid = (B,)
        _sum_nan_kernel[grid](
            x, out, B, C, HW,
            float("-inf"), float("inf"),
            BLK=BLK,
        )
        return out
