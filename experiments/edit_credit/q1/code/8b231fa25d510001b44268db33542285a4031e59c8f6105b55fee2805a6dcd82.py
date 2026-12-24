import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_reduce(
    X, S1, S2,
    SP, CHUNK,
    SPLIT,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    s = pid % SPLIT
    nc = (pid // SPLIT).to(tl.int64)

    offs = s * CHUNK + tl.arange(0, BLOCK_SIZE)
    mask = offs < SP

    x = tl.load(X + nc * SP + offs, mask=mask, other=0.0).to(tl.float32)
    x = tl.where(mask, x, 0.0)
    s1 = tl.sum(x, 0)
    s2 = tl.sum(x * x, 0)
    tl.atomic_add(S1 + nc, s1)
    tl.atomic_add(S2 + nc, s2)


@triton.jit
def _gn_apply(
    X, S1, S2, W, B, OUT,
    SP, CHUNK,
    EPS, AFFINE,
    SPLIT,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    s = pid % SPLIT
    nc = (pid // SPLIT).to(tl.int64)

    mean = tl.load(S1 + nc) / SP
    m2 = tl.load(S2 + nc) / SP
    var = m2 - mean * mean
    rstd = tl.rsqrt(var + EPS)

    offs = s * CHUNK + tl.arange(0, BLOCK_SIZE)
    mask = offs < SP
    base = nc * SP
    x = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
    y = (x - mean) * rstd
    if AFFINE:
        w = tl.load(W + nc)
        b = tl.load(B + nc)
        y = y * w + b
    tl.store(OUT + base + offs, y.to(OUT.dtype.element_ty), mask=mask)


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
        NC = N * C
        out = torch.empty_like(x)

        CHUNK = 98
        SPLIT = (SP + CHUNK - 1) // CHUNK
        BLOCK_SIZE = triton.next_power_of_2(CHUNK)

        s1 = torch.zeros(NC, dtype=torch.float32, device=x.device)
        s2 = torch.zeros(NC, dtype=torch.float32, device=x.device)
        w = self.weight if self.affine else x
        b = self.bias if self.affine else x

        _gn_reduce[(NC * SPLIT,)](
            x, s1, s2, SP, CHUNK, SPLIT, BLOCK_SIZE=BLOCK_SIZE,
        )
        _gn_apply[(NC * SPLIT,)](
            x, s1, s2, w, b, out, SP, CHUNK, self.eps, self.affine, SPLIT,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
