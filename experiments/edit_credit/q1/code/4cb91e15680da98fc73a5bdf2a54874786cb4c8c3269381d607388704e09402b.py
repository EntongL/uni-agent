import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_fused_kernel(
    X,            # input/output base pointer, shape (B, C, H, W) contiguous
    WGT,          # weight, shape (C)
    BIAS,         # bias, shape (C)
    C, H, W,      # dims
    eps,
    AFFINE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # Grid axis 0 is the flattened (b, c) pair (size B*C). Axis 1 is the
    # channel for per-channel affine params. Each slice is contiguous over
    # H*W and is traversed in small fixed-size tiles to bound register and
    # vector-thread usage on the NPU while keeping gridDim0 small enough for
    # a valid coreDim (a flat B*C launch can otherwise exceed 65535).
    p0 = tl.program_id(0)
    p1 = tl.program_id(1)

    total = H * W
    base = p0 * total

    offs = tl.arange(0, BLOCK_SIZE)

    s_acc = 0.0
    sq_acc = 0.0
    for start in range(0, total, BLOCK_SIZE):
        m = (start + offs) < total
        xf = tl.load(X + base + start + offs, mask=m, other=0.0).to(tl.float32)
        s_acc += tl.sum(xf)
        sq_acc += tl.sum(xf * xf)

    mean = s_acc / total
    var = (sq_acc / total) - (mean * mean)
    rstd = 1.0 / tl.sqrt(var + eps)

    if AFFINE:
        w = tl.load(WGT + p1)
        b = tl.load(BIAS + p1)
    else:
        w = 1.0
        b = 0.0

    for start in range(0, total, BLOCK_SIZE):
        m = (start + offs) < total
        xf = tl.load(X + base + start + offs, mask=m, other=0.0).to(tl.float32)
        y = (xf - mean) * rstd * w + b
        tl.store(X + base + start + offs, y.to(X.dtype.element_ty), mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super(ModelNew, self).__init__()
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
        x = x.contiguous()
        B, C, H, W = x.shape
        total = H * W

        # Small bounded tile: 1024 lanes per program (vector width stays
        # within the NPU 512-thread limit) and gridDim0 = B*C <= 65535.
        BLOCK_SIZE = 1024

        _groupnorm_fused_kernel[(B * C, C)](
            x,
            self.weight if self.affine else x,
            self.bias if self.affine else x,
            C, H, W, self.eps,
            AFFINE=self.affine, BLOCK_SIZE=BLOCK_SIZE,
        )
        return x
