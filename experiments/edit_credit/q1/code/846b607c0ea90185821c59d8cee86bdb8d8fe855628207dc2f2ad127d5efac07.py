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
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    total = N * HW
    for i in tl.range(0, total, npg):
        offs_hw = i + tl.arange(0, 256)
        n = offs_hw // HW
        r = offs_hw % HW
        base = n * C * HW + r

        for c in tl.range(0, C):
            xv = tl.load(X + base + c * HW)
            gv = tl.load(G + c)
            bv = tl.load(B + c)
            m = tl.load(BnMean + c)
            v = tl.load(BnVar + c)
            rstd = 1.0 / tl.sqrt(v + eps)
            yv = (xv - m) * rstd * gv + bv
            if c == 0:
                prod = yv
            else:
                prod = prod * yv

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

        grid = (256,)
        _bn2d_prod_kernel[grid](
            x, gamma, beta,
            Wd, bn.running_mean, bn.running_var,
            out,
            N, C, HW, bn.eps,
        )
        return out
