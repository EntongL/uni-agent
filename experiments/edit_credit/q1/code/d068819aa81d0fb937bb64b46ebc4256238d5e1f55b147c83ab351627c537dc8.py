import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_cat_kernel(
    x1, x2,
    out,
    eps,
    B, C1, C2, HW,
    BLOCK: tl.constexpr,
):
    # BatchNorm2d (train mode): each channel normalized over (N, H, W).
    # One program per output channel c in [0, C1+C2).
    c = tl.program_id(0)
    C = C1 + C2
    if c < C1:
        src = x1
        cc = c
        CSC = C1
    else:
        src = x2
        cc = c - C1
        CSC = C2

    # For input channel cc, element (b, hw) lives at b*(CSC*HW) + cc*HW + hw.
    # For output channel c,  element (b, hw) lives at b*(C*HW) + c*HW + hw.
    total = B * HW
    mean_acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, total, BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total
        b = idx // HW
        hw = idx % HW
        off = b * (CSC * HW) + cc * HW + hw
        v = tl.load(src + off, mask=mask, other=0.0).to(tl.float32)
        mean_acc += v
    mean = tl.sum(mean_acc) / total

    var_acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, total, BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total
        b = idx // HW
        hw = idx % HW
        off = b * (CSC * HW) + cc * HW + hw
        v = tl.load(src + off, mask=mask, other=0.0).to(tl.float32)
        d = v - mean
        var_acc += d * d
    var = tl.sum(var_acc) / total
    rstd = 1.0 / tl.sqrt(var + eps)

    for start in range(0, total, BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total
        b = idx // HW
        hw = idx % HW
        off = b * (CSC * HW) + cc * HW + hw
        v = tl.load(src + off, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * rstd
        ooff = b * (C * HW) + c * HW + hw
        tl.store(out + ooff, y.to(out.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5

    def forward(self, x1, x2):
        B, C1, H, W = x1.shape
        C2 = x2.shape[1]
        HW = H * W
        out = torch.empty((B, C1 + C2, H, W), device=x1.device, dtype=x1.dtype)
        BLOCK = 1024
        grid = (C1 + C2,)
        _bn_cat_kernel[grid](
            x1, x2, out,
            self.eps,
            B, C1, C2, HW,
            BLOCK=BLOCK,
        )
        return out
