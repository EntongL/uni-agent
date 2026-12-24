import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Fixed grid of 256 programs; each program strides over the outer (batch) rows via
# tl.num_programs(0). For each row it tiles the full F-length feature vector into
# FEAT_BLOCK-sized chunks, accumulating dot / |a|^2 / |b|^2 in fp32, then writes the
# cosine similarity. Tiling keeps the per-iteration local (UB) buffer small.
NPROG = 256
FEAT_BLOCK = 4096


@triton.jit
def _cosine_rows_kernel(
    X1, X2, OUT,
    N, F,
    FEAT_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    offs = tl.arange(0, FEAT_BLOCK)
    nfeat = tl.cdiv(F, FEAT_BLOCK)
    for row in tl.range(pid, N, nprog):
        base = row * F
        dot = tl.zeros((), dtype=tl.float32)
        na = tl.zeros((), dtype=tl.float32)
        nb = tl.zeros((), dtype=tl.float32)
        for fb in range(nfeat):
            foffs = fb * FEAT_BLOCK + offs
            fmask = foffs < F
            a = tl.load(X1 + base + foffs, mask=fmask, other=0.0).to(tl.float32)
            b = tl.load(X2 + base + foffs, mask=fmask, other=0.0).to(tl.float32)
            dot += tl.sum(a * b)
            na += tl.sum(a * a)
            nb += tl.sum(b * b)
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

        # Treat the flattened tensor as a 2-D matrix [N, F]:
        #   N = prod(shape[:start_dim])            (outer / batch rows)
        #   F = prod(shape[start_dim:rank])        (full flattened feature axis)
        # Cosine similarity reduces the full feature axis F -> output [N].
        # Layout scalars come from plain integer math on the shape tuple (no loops,
        # no tensor reductions); the operator computation stays in Triton.
        dims = tuple(x1.shape)
        N = math.prod(dims[:start_dim]) if start_dim > 0 else 1
        F = math.prod(dims[start_dim:]) if start_dim < rank else 1

        x1f = x1.contiguous()
        x2f = x2.contiguous()
        dev = x1.device

        if N == 0:
            return torch.empty((N,), dtype=torch.float32, device=dev)

        out = torch.empty((N,), dtype=torch.float32, device=dev)

        grid = (NPROG,)
        _cosine_rows_kernel[grid](x1f, x2f, out, N, F, FEAT_BLOCK=FEAT_BLOCK)

        return out
