import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_prod_kernel(X, W, B, RM, RV, OUT,
                      N, C, H, Wd, eps,
                      BLOCK_C: tl.constexpr, BLOCK_H: tl.constexpr):
    n = tl.program_id(0)
    h = tl.program_id(1)
    w = tl.program_id(2)

    offs_c = tl.arange(0, BLOCK_C)
    offs_h = tl.arange(0, BLOCK_H)
    cc = offs_c[:, None]
    hh = offs_h[None, :]

    base = X + n * C * H * Wd + h * Wd + w
    x = tl.load(base + cc * H * Wd + hh * Wd)
    wv = tl.load(W + offs_c)
    bv = tl.load(B + offs_c)
    rm = tl.load(RM + offs_c)
    rv = tl.load(RV + offs_c)

    y = (x - rm) / tl.sqrt(rv + eps)
    y = y * wv[:, None] + bv[:, None]

    prod = tl.prod(y, 0)
    out_base = OUT + n * H * Wd + h * Wd + w
    tl.store(out_base + hh * Wd, prod)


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

        out = torch.empty((N, 1, H, Wd), device=x.device, dtype=x.dtype)
        grid = (N, H, Wd)
        _bn2d_prod_kernel[grid](x, w, b, rm, rv, out, N, C, H, Wd, eps,
                                BLOCK_C=triton.next_power_of_2(C), BLOCK_H=1)
        return out
