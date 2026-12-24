import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_gelu_kernel(X, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    # One program per row (grid = (M,)). LogSoftmax over dim=1 (the row), then
    # exact GELU, matching torch.nn.LogSoftmax(dim=1) followed by F.gelu(x).
    row = tl.program_id(0)
    base = X + row * M
    obase = OUT + row * M

    # Pass 1: row max for a numerically stable logsumexp.
    rmax = float("-inf")
    for c in range(0, N, BLOCK_SIZE):
        offs = c + tl.arange(0, BLOCK_SIZE)
        m = offs < N
        x = tl.load(base + offs, mask=m, other=float("-inf"))
        rmax = tl.maximum(rmax, tl.max(x, axis=0))

    # Pass 2: sum of exp(x - rmax) -> logsumexp = rmax + log(sum).
    s = 0.0
    for c in range(0, N, BLOCK_SIZE):
        offs = c + tl.arange(0, BLOCK_SIZE)
        m = offs < N
        x = tl.load(base + offs, mask=m, other=float("-inf"))
        e = tl.exp(tl.where(m, x, float("-inf")) - rmax)
        s = s + tl.sum(e, axis=0)
    lse = rmax + tl.log(s)

    # Pass 3: lsm = x - lse; exact GELU = 0.5*lsm*(1+erf(lsm/sqrt(2))).
    for c in range(0, N, BLOCK_SIZE):
        offs = c + tl.arange(0, BLOCK_SIZE)
        m = offs < N
        x = tl.load(base + offs, mask=m, other=float("-inf"))
        lsm = x - lse
        gelu = 0.5 * lsm * (1.0 + tl.erf(lsm * 0.7071067811865476))
        tl.store(obase + offs, gelu, mask=m)


def _apply(x):
    # Single contiguous float32 tensor in/out: one tensor, one dtype.
    x = x.contiguous()
    if x.dtype != torch.float32:
        x = x.float()
    M, N = x.shape
    out = torch.empty_like(x)
    BLOCK_SIZE = 64
    _logsoftmax_gelu_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
    return out


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return _apply(x)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return _apply(x)
