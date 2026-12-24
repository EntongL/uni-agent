import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_kernel(
    X, W, B, OUT,
    SP: tl.constexpr,
    NCHUNKS,
    EPS,
    AFFINE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # GroupNorm with num_groups == num_channels: the reduction region for a
    # channel slice is exactly its SP spatial elements, laid out contiguously
    # at base = (n*C + c) * SP.  One program per (n, c) pair; each loads the
    # spatial region in CHUNK-wide chunks (small width, no OOB), accumulates an
    # exact per-region mean / variance, then normalizes and applies the
    # per-channel affine in a second pass.
    pid = tl.program_id(0)
    base = pid * SP
    offs = tl.arange(0, BLOCK_SIZE)

    # Load the per-channel affine scalars up front so the values are in scope
    # in every branch below (a load placed inside an earlier `if` block is not
    # reliably visible to a later `if` branch in Triton's control flow).
    if AFFINE:
        w = tl.load(W + pid)
        b = tl.load(B + pid)

    # ---- pass 1: exact sum and sum-of-squares over the spatial region ----
    s1 = tl.zeros((), tl.float32)
    s2 = tl.zeros((), tl.float32)
    for i in range(0, NCHUNKS):
        o = i * BLOCK_SIZE + offs
        m = o < SP
        x = tl.load(X + base + o, mask=m, other=0.0).to(tl.float32)
        x = tl.where(m, x, 0.0)
        s1 += tl.sum(x, 0)
        s2 += tl.sum(x * x, 0)
    mean = s1 / SP
    var = s2 / SP - mean * mean
    rstd = tl.rsqrt(var + EPS)

    # ---- pass 2: normalize + per-channel affine ----
    for i in range(0, NCHUNKS):
        o = i * BLOCK_SIZE + offs
        m = o < SP
        x = tl.load(X + base + o, mask=m, other=0.0).to(tl.float32)
        y = (x - mean) * rstd
        if AFFINE:
            y = y * w + b
        tl.store(OUT + base + o, y.to(OUT.dtype.element_ty), mask=m)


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
        CHUNK = 64
        nchunks = (SP + CHUNK - 1) // CHUNK
        w = self.weight if self.affine else x
        b = self.bias if self.affine else x
        _groupnorm_kernel[(NC,)](
            x, w, b, out, SP, nchunks, self.eps, self.affine,
            BLOCK_SIZE=CHUNK,
        )
        return out
