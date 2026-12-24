import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_prod_kernel(X, W, B, RM, RV, OUT,
                      N, C, H, Wd, eps,
                      BLOCK_C: tl.constexpr):
    n = tl.program_id(0)
    h = tl.program_id(1)
    w = tl.program_id(2)

    base = X + n * C * H * Wd + h * Wd + w
    prod = 1.0
    for c in tl.static_range(BLOCK_C):
        if c < C:
            x = tl.load(base + c * H * Wd)
            wv = tl.load(W + c)
            bv = tl.load(B + c)
            rm = tl.load(RM + c)
            rv = tl.load(RV + c)
            y = (x - rm) / tl.sqrt(rv + eps)
            y = y * wv + bv
            prod = prod * y

    tl.store(OUT + n * H * Wd + h * Wd + w, prod)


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
                                BLOCK_C=triton.next_power_of_2(C))
        return out
