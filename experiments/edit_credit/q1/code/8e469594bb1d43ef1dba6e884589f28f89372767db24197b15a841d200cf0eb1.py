import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_reduce_kernel(
    X, SUM, SUMSQ,
    C, HW,
    BLOCK_HW: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C

    csum = tl.zeros((BLOCK_C,), dtype=tl.float32)
    csumsq = tl.zeros((BLOCK_C,), dtype=tl.float32)

    for r in tl.range(0, HW, BLOCK_HW):
        offs_hw = r + tl.arange(0, BLOCK_HW)
        mask_hw = offs_hw < HW
        mask = mask_hw[:, None] & mask_c[None, :]
        base = offs_c[None, :] * HW + offs_hw[:, None]
        xv = tl.load(X + base, mask=mask, other=0.0)
        csum += tl.sum(xv, axis=0)
        csumsq += tl.sum(xv * xv, axis=0)

    tl.atomic_add(SUM + offs_c, csum, mask=mask_c)
    tl.atomic_add(SUMSQ + offs_c, csumsq, mask=mask_c)


@triton.jit
def _bn2d_prod_kernel(
    X, G, B, SUM, SUMSQ,
    OUT,
    C, HW,
    inv_count, eps,
    BLOCK_HW: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    total = HW
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C

    ssum = tl.load(SUM + offs_c, mask=mask_c, other=0.0)
    ssumsq = tl.load(SUMSQ + offs_c, mask=mask_c, other=0.0)
    mean = ssum * inv_count
    var = ssumsq * inv_count - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = 1.0 / tl.sqrt(var + eps)

    for i in tl.range(0, total, npg):
        offs_hw = i + tl.arange(0, BLOCK_HW)
        mask_hw = offs_hw < total
        mask = mask_hw[:, None] & mask_c[None, :]
        base = offs_c[None, :] * HW + offs_hw[:, None]
        xv = tl.load(X + base, mask=mask, other=0.0)
        gv = tl.load(G + offs_c, mask=mask_c, other=0.0)
        bv = tl.load(B + offs_c, mask=mask_c, other=0.0)
        yv = (xv - mean[None, :]) * rstd[None, :] * gv[None, :] + bv[None, :]
        yv = tl.where(mask, yv, 1.0)
        prod = tl.sum(yv, axis=1)
        tl.store(OUT + offs_hw, prod, mask=mask_hw)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.batchnorm2d = nn.BatchNorm2d(
            num_features, eps=eps, momentum=momentum, affine=affine, track_running_stats=track_running_stats
        )
        self.num_features = num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, Wd = x.shape
        HW = H * Wd
        bn = self.batchnorm2d
        if bn.affine:
            gamma = bn.weight
            beta = bn.bias
        else:
            gamma = torch.ones(C, device=x.device, dtype=x.dtype)
            beta = torch.zeros(C, device=x.device, dtype=x.dtype)

        sumc = torch.zeros(C, device=x.device, dtype=torch.float32)
        sumsqc = torch.zeros(C, device=x.device, dtype=torch.float32)
        _bn2d_reduce_kernel[(256,)](
            x, sumc, sumsqc,
            C, HW,
            BLOCK_HW=256,
            BLOCK_C=max(1, triton.next_power_of_2(C)),
        )

        out = torch.empty((N, 1, H, Wd), device=x.device, dtype=x.dtype)
        inv_count = 1.0 / float(N * HW)
        _bn2d_prod_kernel[(256,)](
            x, gamma, beta, sumc, sumsqc,
            out,
            C, HW,
            inv_count, bn.eps,
            BLOCK_HW=256,
            BLOCK_C=max(1, triton.next_power_of_2(C)),
        )
        return out
