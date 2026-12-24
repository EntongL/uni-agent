import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_kernel(
    X, W, B, OUT,
    SP, CHUNK,
    EPS, AFFINE,
    SPLIT,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    base = pid * SP

    # ---- pass 1: exact mean / E[x^2] over the full (c, spatial) region ----
    csum = tl.zeros((), tl.float32)
    csq = tl.zeros((), tl.float32)
    for i in tl.static_range(SPLIT):
        offs = i * CHUNK + tl.arange(0, BLOCK_SIZE)
        m = offs < SP
        x = tl.load(X + base + offs, mask=m, other=0.0).to(tl.float32)
        x = tl.where(m, x, 0.0)
        csum += tl.sum(x, 0)
        csq += tl.sum(x * x, 0)
    mean = csum / SP
    var = csq / SP - mean * mean
    rstd = tl.rsqrt(var + EPS)

    # ---- pass 2: normalize + affine ----
    for i in tl.static_range(SPLIT):
        offs = i * CHUNK + tl.arange(0, BLOCK_SIZE)
        m = offs < SP
        x = tl.load(X + base + offs, mask=m, other=0.0).to(tl.float32)
        y = (x - mean) * rstd
        if AFFINE:
            w = tl.load(W + pid)
            b = tl.load(B + pid)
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

        CHUNK = 98
        SPLIT = (SP + CHUNK - 1) // CHUNK
        BLOCK_SIZE = triton.next_power_of_2(CHUNK)
        NC = N * C

        w = self.weight if self.affine else x
        b = self.bias if self.affine else x

        _groupnorm_kernel[(NC,)](
            x, w, b, out, SP, CHUNK, self.eps, self.affine, SPLIT,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
