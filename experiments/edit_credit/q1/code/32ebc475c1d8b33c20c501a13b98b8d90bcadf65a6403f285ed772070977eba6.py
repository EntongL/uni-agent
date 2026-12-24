import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_kernel(X, W, B, OUT, eps, M,
               HW: tl.constexpr, HW_B: tl.constexpr,
               AFFINE: tl.constexpr, OUT_FP: tl.constexpr):
    # Each (n, c) row (N*C = M rows) is its own GroupNorm group (num_groups=C).
    # Fixed grid of 256 programs; each loops over its tile of rows via
    # tl.num_programs(0). Per-row reduction is self-contained, so a fixed
    # launch grid stays correct.
    npg = tl.num_programs(0)
    row = tl.program_id(0)
    while row < M:
        base = row.to(tl.int64) * HW
        offs = base + tl.arange(0, HW_B)
        mask = tl.arange(0, HW_B) < HW
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)

        mean = tl.sum(x, axis=0) / HW
        sq = tl.sum(x * x, axis=0) / HW
        var = tl.maximum(sq - mean * mean, 0.0)
        rstd = 1.0 / tl.sqrt(var + eps)

        if AFFINE:
            w = tl.load(W + row)
            b = tl.load(B + row)
            y = (x - mean) * rstd * w + b
        else:
            y = (x - mean) * rstd

        if OUT_FP:
            tl.store(OUT + offs, y, mask=mask)
        else:
            tl.store(OUT + offs, y.to(OUT.dtype.element_ty), mask=mask)

        row += npg


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.weight = None
            self.bias = None

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        M = N * C
        out = torch.empty_like(x)
        HW_B = triton.next_power_of_2(HW)
        _gn_kernel[(256,)](x, self.weight, self.bias, out, self.eps, M,
                           HW=HW, HW_B=HW_B,
                           AFFINE=bool(self.affine),
                           OUT_FP=(out.dtype == torch.float32))
        return out
