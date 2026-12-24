import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_prod_kernel(
    X, G, B,
    W, BnMean, BnVar,
    OUT,
    N, C, HW, eps,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    total = N * HW
    for start in tl.range(0, total, npg):
        offs_hw = start + pid
        n = offs_hw // HW
        r = offs_hw % HW
        base = n * C * HW + r

        prod = 1.0
        for c in tl.range(0, C, BLOCK_C):
            offs_c = c + tl.arange(0, BLOCK_C)
            mask_c = offs_c < C
            xv = tl.load(X + base + offs_c * HW, mask=mask_c, other=0.0)
            gv = tl.load(G + offs_c, mask=mask_c, other=1.0)
            bv = tl.load(B + offs_c, mask=mask_c, other=0.0)
            m = tl.load(BnMean + offs_c, mask=mask_c, other=0.0)
            v = tl.load(BnVar + offs_c, mask=mask_c, other=1.0)
            rstd = 1.0 / tl.sqrt(v + eps)
            yv = (xv - m) * rstd * gv + bv
            yv = tl.where(mask_c, yv, 1.0)
            prod = prod * tl.sum(yv, axis=0)

        tl.store(OUT + offs_hw, prod)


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
        out = torch.empty((N, 1, H, Wd), device=x.device, dtype=x.dtype)

        BLOCK_C = max(1, triton.next_power_of_2(C))
        grid = (256,)
        _bn2d_prod_kernel[grid](
            x, gamma, beta,
            Wd, bn.running_mean, bn.running_var,
            out,
            N, C, HW, bn.eps,
            BLOCK_C=BLOCK_C,
        )
        return out
