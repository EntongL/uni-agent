import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reduce a 1-D HW vector to a scalar using a 2-D block reduction, which is the
# robust primitive on this backend (plain 1-D axis-0 scalar reduce misbehaves).
# HW is fixed at launch and equals ROWS*COLS exactly.
@triton.jit
def _reduce_scalar(v, ROWS: tl.constexpr, COLS: tl.constexpr):
    v2 = tl.reshape(v, (ROWS, COLS))
    s1 = tl.sum(v2, 1)          # shape [ROWS]
    s0 = tl.sum(s1, 0)          # scalar
    return s0


@triton.jit
def _gn_fwd_kernel(
    X, W, B, Y,
    N, C, HW, eps,
    ROWS: tl.constexpr, COLS: tl.constexpr, BLOCK_HW: tl.constexpr,
):
    c = tl.program_id(0)
    w = tl.load(W + c)
    b = tl.load(B + c)

    offs = tl.arange(0, BLOCK_HW)
    mask = offs < HW

    for n in tl.range(0, N):
        base = (n * C + c) * HW
        x = tl.load(X + base + offs, mask=mask, other=0.0)

        s = tl.where(mask, x, 0.0)
        mean = _reduce_scalar(s, ROWS, COLS) / HW

        d = tl.where(mask, x - mean, 0.0)
        var = _reduce_scalar(d * d, ROWS, COLS) / HW
        rstd = 1.0 / tl.sqrt(var + eps)

        y = (x - mean) * rstd * w + b
        tl.store(Y + base + offs, y, mask=mask)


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
        BLOCK_HW = triton.next_power_of_2(HW)
        # factor BLOCK_HW into ROWS*COLS (both >=1), prefer COLS small
        cols = 1
        while cols * cols < BLOCK_HW:
            cols += 1
        if BLOCK_HW % cols == 0:
            rows = BLOCK_HW // cols
        else:
            rows = BLOCK_HW
            cols = 1
        _gn_fwd_kernel[(C,)](
            x, self.weight, self.bias, y,
            N, C, HW, eps,
            ROWS=rows, COLS=cols, BLOCK_HW=BLOCK_HW,
        )
        return y
