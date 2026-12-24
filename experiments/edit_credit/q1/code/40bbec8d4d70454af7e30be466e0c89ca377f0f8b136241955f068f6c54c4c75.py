import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_prod_kernel(X, W, B, RM, RV, OUT,
                      C, H, Wd, eps, HW,
                      BLOCK_HW: tl.constexpr, BLOCK_C: tl.constexpr):
    n = tl.program_id(0)
    hb = tl.program_id(1)

    offs_w = tl.arange(0, BLOCK_HW)
    offs_hw = hb * BLOCK_HW + offs_w
    hw_mask = offs_hw < HW

    row_base = n * C * H * Wd + offs_hw // Wd * Wd + (offs_hw % Wd)

    prod = tl.full((BLOCK_HW,), 1.0, dtype=X.dtype.element_ty)
    for c in tl.static_range(BLOCK_C):
        if c < C:
            x = tl.load(X + row_base + c * H * Wd, mask=hw_mask, other=0.0)
            wv = tl.load(W + c)
            bv = tl.load(B + c)
            rm = tl.load(RM + c)
            rv = tl.load(RV + c)
            y = (x - rm) / tl.sqrt(rv + eps)
            y = y * wv + bv
            prod = prod * y

    tl.store(OUT + n * HW + offs_hw, prod, mask=hw_mask)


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
        out = torch.empty((N, 1, H, Wd), device=x.device, dtype=torch.float32)

        # ~256 programs total (16 per batch x 16), each covering a BLOCK_HW chunk of (H*W).
        NPB = 16
        BLOCK_HW = triton.next_power_of_2(triton.cdiv(HW, NPB))
        if BLOCK_HW < 1:
            BLOCK_HW = 1
        NPB = triton.cdiv(HW, BLOCK_HW)
        while N * NPB > 65535:
            BLOCK_HW *= 2
            NPB = triton.cdiv(HW, BLOCK_HW)
        while N * NPB < 16:
            NPB *= 2
            BLOCK_HW = triton.next_power_of_2(triton.cdiv(HW, NPB))
            if BLOCK_HW < 1:
                BLOCK_HW = 1

        grid = (N, NPB)
        _bn2d_prod_kernel[grid](x, w, b, rm, rv, out, C, H, Wd, eps, HW,
                                BLOCK_HW=BLOCK_HW, BLOCK_C=triton.next_power_of_2(C))
        return out
