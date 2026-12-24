import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_fwd_kernel(
    X, W, B, Y,
    HW, eps,
    BLOCK_HW: tl.constexpr,
):
    pid = tl.program_id(0)
    base = X + pid * HW

    # ---- pass 1: mean ----
    s = tl.zeros((), dtype=X.dtype.element_ty)
    for i in tl.range(0, HW, BLOCK_HW):
        offs = i + tl.arange(0, BLOCK_HW)
        m = offs < HW
        x = tl.load(base + offs, mask=m, other=0.0)
        s += tl.sum(tl.where(m, x, 0.0), 1)
    mean = s / HW

    # ---- pass 2: variance ----
    q = tl.zeros((), dtype=X.dtype.element_ty)
    for i in tl.range(0, HW, BLOCK_HW):
        offs = i + tl.arange(0, BLOCK_HW)
        m = offs < HW
        x = tl.load(base + offs, mask=m, other=0.0)
        d = tl.where(m, x - mean, 0.0)
        q += tl.sum(d * d, 1)
    var = q / HW
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + pid)
    b = tl.load(B + pid)

    # ---- pass 3: write ----
    for i in tl.range(0, HW, BLOCK_HW):
        offs = i + tl.arange(0, BLOCK_HW)
        m = offs < HW
        x = tl.load(base + offs, mask=m, other=0.0)
        y = (x - mean) * rstd * w + b
        tl.store(Y + pid * HW + offs, y, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        y = torch.empty_like(x)
        eps = self.eps
        BLOCK_HW = 256
        _gn_fwd_kernel[(C,)](
            x, self.weight, self.bias, y,
            HW, eps,
            BLOCK_HW=BLOCK_HW,
        )
        return y
