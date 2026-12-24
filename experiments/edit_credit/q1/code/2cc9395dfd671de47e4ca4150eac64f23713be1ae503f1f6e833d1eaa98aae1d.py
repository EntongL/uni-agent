import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_fused_kernel(
    X,            # input base pointer, shape (B, C, H, W) contiguous
    OUT,          # output base pointer, same shape
    WGT,          # weight, shape (C)
    BIAS,         # bias, shape (C)
    C, H, W,      # dims
    eps,
    AFFINE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # One program per (b, c) slice. Each slice is contiguous over H*W.
    # The slice is traversed in fixed-size tiles to keep the per-program
    # thread count bounded on hardware that limits a single coreDim.
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    base = (pid_b * C + pid_c) * (H * W)
    total = H * W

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
        w = tl.load(WGT + pid_c)
        b = tl.load(BIAS + pid_c)
    else:
        w = 1.0
        b = 0.0

    for start in range(0, total, BLOCK_SIZE):
        m = (start + offs) < total
        xf = tl.load(X + base + start + offs, mask=m, other=0.0).to(tl.float32)
        y = (xf - mean) * rstd * w + b
        tl.store(OUT + base + start + offs, y.to(OUT.dtype.element_ty), mask=m)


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

        out = torch.empty_like(x)
        # Fixed bounded tile: 4096 lanes per program (32768 threads, well
        # under the 65535 single-coreDim limit); the slice is tiled over H*W.
        BLOCK_SIZE = 4096

        _groupnorm_fused_kernel[(B, C)](
            x, out,
            self.weight if self.affine else x,
            self.bias if self.affine else x,
            C, H, W, self.eps,
            AFFINE=self.affine, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
