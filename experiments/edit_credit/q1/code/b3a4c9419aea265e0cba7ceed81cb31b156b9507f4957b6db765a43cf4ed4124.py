import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(X, W, B, RM, RV, OUT,
                 N, C, H, Wd, eps, HW, NPB,
                 BLOCK_HW: tl.constexpr):
    n = tl.program_id(0)
    hb = tl.program_id(1)

    offs_w = tl.arange(0, BLOCK_HW)
    offs_hw = hb * BLOCK_HW + offs_w
    hw_mask = offs_hw < HW
    h = offs_hw // Wd
    w = offs_hw % Wd

    base = n * C * H * Wd + h * Wd + w

    x0 = tl.load(X + base + 0 * H * Wd, mask=hw_mask, other=0.0)
    x1 = tl.load(X + base + 1 * H * Wd, mask=hw_mask, other=0.0)
    x2 = tl.load(X + base + 2 * H * Wd, mask=hw_mask, other=0.0)
    rm0 = tl.load(RM + 0, mask=hw_mask, other=0.0)
    rm1 = tl.load(RM + 1, mask=hw_mask, other=0.0)
    rm2 = tl.load(RM + 2, mask=hw_mask, other=0.0)
    rv0 = tl.load(RV + 0, mask=hw_mask, other=0.0)
    rv1 = tl.load(RV + 1, mask=hw_mask, other=0.0)
    rv2 = tl.load(RV + 2, mask=hw_mask, other=0.0)
    w0 = tl.load(W + 0, mask=hw_mask, other=0.0)
    w1 = tl.load(W + 1, mask=hw_mask, other=0.0)
    w2 = tl.load(W + 2, mask=hw_mask, other=0.0)
    b0 = tl.load(B + 0, mask=hw_mask, other=0.0)
    b1 = tl.load(B + 1, mask=hw_mask, other=0.0)
    b2 = tl.load(B + 2, mask=hw_mask, other=0.0)

    s0 = tl.sqrt(rv0 + eps)
    s1 = tl.sqrt(rv1 + eps)
    s2 = tl.sqrt(rv2 + eps)
    y0 = (x0 - rm0) / s0 * w0 + b0
    y1 = (x1 - rm1) / s1 * w1 + b1
    y2 = (x2 - rm2) / s2 * w2 + b2
    prod = y0 * y1 * y2

    sqrt2y1 = tl.sqrt(2.0 * y1)
    sqrt3y1 = tl.sqrt(3.0 * y1)
    ratio = (sqrt(2.0) / sqrt(3.0)) * y1
    inv_sqrt_rv1 = 1.0 / s1

    baseo = n * HW * 8 + offs_hw * 8
    tl.store(OUT + baseo + 0, x1, mask=hw_mask)
    tl.store(OUT + baseo + 1, rm1, mask=hw_mask)
    tl.store(OUT + baseo + 2, rv1, mask=hw_mask)
    tl.store(OUT + baseo + 3, w1, mask=hw_mask)
    tl.store(OUT + baseo + 4, b1, mask=hw_mask)
    tl.store(OUT + baseo + 5, sqrt2y1, mask=hw_mask)
    tl.store(OUT + baseo + 6, sqrt3y1, mask=hw_mask)
    tl.store(OUT + baseo + 7, ratio, mask=hw_mask)
    tl.store(OUT + baseo + 8, inv_sqrt_rv1, mask=hw_mask)
    tl.store(OUT + baseo + 9, y1, mask=hw_mask)
    tl.store(OUT + baseo + 10, prod, mask=hw_mask)
    tl.store(OUT + baseo + 11, x0, mask=hw_mask)
    tl.store(OUT + baseo + 12, x2, mask=hw_mask)
    tl.store(OUT + baseo + 13, y0, mask=hw_mask)
    tl.store(OUT + baseo + 14, y2, mask=hw_mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.batchnorm2d = nn.BatchNorm2d(
            num_features, eps=eps, momentum=momentum, affine=affine, track_running_stats=track_running_stats
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bn = self.batchnorm2d
        N, C, H, Wd = x.shape
        eps = bn.eps
        if not bn.affine:
            w = torch.ones(C, device=x.device, dtype=x.dtype)
            b = torch.zeros(C, device=x.device, dtype=x.dtype)
        else:
            w = bn.weight
            b = bn.bias
        rm = bn.running_mean
        rv = bn.running_var

        HW = H * Wd
        out = torch.empty((N, 1, H, Wd, 15), device=x.device, dtype=torch.float32)

        NPB = 16
        BLOCK_HW = triton.next_power_of_2(triton.cdiv(HW, NPB))
        if BLOCK_HW < 1:
            BLOCK_HW = 1
        NPB = triton.cdiv(HW, BLOCK_HW)
        while N * NPB > 65535:
            BLOCK_HW *= 2
            NPB = triton.cdiv(HW, BLOCK_HW)

        grid = (N, NPB)
        _diag_kernel[grid](x, w, b, rm, rv, out, N, C, H, Wd, eps, HW, NPB,
                           BLOCK_HW=BLOCK_HW)
        return out
