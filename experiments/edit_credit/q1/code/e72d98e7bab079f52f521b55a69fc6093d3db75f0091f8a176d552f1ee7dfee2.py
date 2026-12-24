import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_kernel(
    X, W, B, OUT,
    SP: tl.constexpr,
    EPS,
    AFFINE: tl.constexpr,
    GRID: tl.constexpr,
    PPG: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # GroupNorm with num_groups == num_channels.  For each (n, c) the reduction
    # region is exactly the SP spatial elements; a channel slice is a contiguous
    # run of SP floats, so its mean / variance are the plain mean / variance of
    # that run.  Each program owns one channel `c` and reads the whole region
    # as a single flat 1-D vector of BLOCK_SIZE = next_pow2(SP) lanes, masked to
    # SP.  Computing the moments from one vectorised tl.sum (no scalar
    # accumulation across loop iterations) is the numerically robust form on
    # Triton-on-Ascend; the affine normalisation is then a flat per-lane map.
    #
    # NC can exceed the 65535-program launch limit, so we launch a fixed GRID
    # of programs and let each sweep PPG channels with a stride of GRID
    # (c = p * PPG + program_id(0)); that covers every channel exactly once,
    # keeps coreDim = GRID <= 65535, and never wraps the grid size in min().
    p = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)

    for pid in range(0, PPG):
        c = p * PPG + pid
        base = c * SP

        # Per-channel affine scalars, loaded up front so they are in scope in
        # every branch below (a load placed inside an earlier `if` block is not
        # reliably visible to a later `if` branch in Triton's control flow).
        if AFFINE:
            w = tl.load(W + c)
            b = tl.load(B + c)

        m = offs < SP
        x = tl.load(X + base + offs, mask=m, other=0.0).to(tl.float32)
        x = tl.where(m, x, 0.0)

        s1 = tl.sum(x, 0)
        s2 = tl.sum(x * x, 0)
        mean = s1 / SP
        var = s2 / SP - mean * mean
        rstd = tl.rsqrt(var + EPS)

        y = (x - mean) * rstd
        if AFFINE:
            y = y * w + b
        tl.store(OUT + base + offs, y.to(OUT.dtype.element_ty), mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.num_groups = num_features
        self.num_channels = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x):
        x = x.contiguous()
        N, C = x.shape[0], x.shape[1]
        SP = x.numel() // (N * C)
        out = torch.empty_like(x)
        NC = N * C
        # flat 1-D vector covering the whole per-channel region
        bs = 1
        while bs < SP:
            bs *= 2
        w = self.weight if self.affine else x
        b = self.bias if self.affine else x
        # fixed grid, each program sweeps PPG channels with stride GRID
        GRID = 16384
        PPG = (NC + GRID - 1) // GRID
        _groupnorm_kernel[(GRID,)](
            x, w, b, out, SP, self.eps, self.affine,
            GRID=GRID, PPG=PPG, BLOCK_SIZE=bs,
        )
        return out
