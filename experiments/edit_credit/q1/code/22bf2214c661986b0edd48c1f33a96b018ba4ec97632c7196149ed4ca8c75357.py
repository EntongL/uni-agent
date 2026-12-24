import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


def _next_pow2(n):
    n = int(n)
    if n <= 1:
        return 1
    p = 1
    while p < n:
        p *= 2
    return p


# Fixed grid of 256 programs; each program strides over the outer (batch) rows via
# tl.num_programs(0). Each row loads its full F-length feature vector (one
# power-of-2 tile) and computes cosine similarity over that feature axis.
NPROG = 256


@triton.jit
def _cosine_rows_kernel(
    X1, X2, OUT,
    N, F,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_SIZE)
    fmask = offs < F
    for row in tl.range(pid, N, nprog):
        base = row * F
        a = tl.load(X1 + base + offs, mask=fmask, other=0.0).to(tl.float32)
        b = tl.load(X2 + base + offs, mask=fmask, other=0.0).to(tl.float32)
        dot = tl.sum(a * b)
        na = tl.sum(a * a)
        nb = tl.sum(b * b)
        denom = tl.sqrt(na) * tl.sqrt(nb)
        denom = tl.where(denom == 0.0, 1.0, denom)
        tl.store(OUT + row, dot / denom)


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=flatten_start_dim, end_dim=flatten_end_dim)

    def forward(self, x1, x2):
        rank = x1.dim()
        start_dim = self.flatten.start_dim
        end_dim = self.flatten.end_dim
        if start_dim < 0:
            start_dim += rank
        if end_dim < 0:
            end_dim += rank
        if end_dim < start_dim:
            end_dim = start_dim

        shape = list(x1.shape)
        # Treat the flattened tensor as a 2-D matrix [N, F]:
        #   N = prod(shape[:start_dim])   (outer / batch rows)
        #   F = prod(shape[start_dim:end_dim+1]) * prod(shape[end_dim+1:rank])
        #       = prod(shape[start_dim:rank])   (full flattened feature axis)
        # Cosine similarity reduces the full feature axis F -> output [N].
        N = 1
        for d in range(start_dim):
            N *= shape[d]
        F = 1
        for d in range(start_dim, rank):
            F *= shape[d]

        x1f = x1.contiguous()
        x2f = x2.contiguous()
        dev = x1.device

        if N == 0:
            return torch.empty((N,), dtype=torch.float32, device=dev)

        out = torch.empty((N,), dtype=torch.float32, device=dev)
        BLOCK_SIZE = _next_pow2(F)

        grid = (NPROG,)
        _cosine_rows_kernel[grid](x1f, x2f, out, N, F, BLOCK_SIZE=BLOCK_SIZE)

        return out
