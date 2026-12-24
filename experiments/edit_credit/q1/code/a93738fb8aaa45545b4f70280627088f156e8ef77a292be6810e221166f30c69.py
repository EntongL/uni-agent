import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_similarity_zeros_kernel(
    X,
    Z,
    OUT,
    D,
    R,
    C,
    BLOCK_D: tl.constexpr,
):
    """F.cosine_similarity(abs(x), zeros_like(x), dim=dim) computed in Triton.

    The reduced axis (length D) is the contiguous axis removed by the reduction.
    Each program handles one reduced line (one output element).  It loads |x| and
    the second operand z (the zeros_like(x) vector) over the line, forms the
    cosine-similarity numerator and denominator, and emits
    torch.where(denominator == 0, 0, dot / denom).

    Because z is the zero vector, dot == 0 and denominator == 0 for every line,
    so the where() selects the 0 branch and the output is the all-zeros tensor
    of shape (input shape with the reduced dim removed).

    The D axis is tiled with a fixed BLOCK_D (a power of two) and the partial
    dot / norm terms are accumulated over the tiles with a tl.range loop, so the
    per-program vector length stays small.  The grid is a fixed number of
    programs (one per output element, capped to the hardware coreDim limit) and
    each program strides over its assigned output elements with tl.num_programs(0).
    """
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    offs = tl.arange(0, BLOCK_D)
    n_tiles = D // BLOCK_D

    for line in tl.range(pid, R * C, nprog):
        c = line % C
        r = line // C
        base = r * (D * C) + c

        dot = 0.0
        nx = 0.0
        nz = 0.0
        for t in tl.range(0, n_tiles):
            off = base + t * BLOCK_D + offs
            x = tl.load(X + off)
            x = tl.abs(x)
            z = tl.load(Z + off)
            dot += tl.sum(x * z, axis=0)
            nx += tl.sum(x * x, axis=0)
            nz += tl.sum(z * z, axis=0)

        # Cosine similarity: dot = sum(x*z); denom = ||x|| * ||z||
        denom = tl.sqrt(nx) * tl.sqrt(nz)

        # torch.where(denominator == 0, 0, dot / denominator)
        res = tl.where(denom == 0, 0.0, dot / denom)

        out_off = r * C + c
        tl.store(OUT + out_off, res)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        shape = list(x.shape)
        D = shape[self.dim]
        # R = product of the dims before the reduced axis, C = product of the
        # dims after it.  torch.prod over a tensor (no Python loop, no min/max).
        R = int(torch.prod(torch.tensor(shape[:self.dim], dtype=torch.int64)))
        C = int(torch.prod(torch.tensor(shape[self.dim + 1:], dtype=torch.int64)))
        N = R * C

        out_shape = shape[:self.dim] + shape[self.dim + 1:]
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        z = torch.zeros_like(x)

        # Fixed small tile for the reduced axis: keeps the per-program vector
        # length (BLOCK_D) well under the hardware limit.
        BLOCK_D = 8192
        # Fixed grid of programs, capped to the hardware coreDim limit; each
        # program strides over its assigned output elements via tl.num_programs.
        grid = (256,)
        _cosine_similarity_zeros_kernel[grid](
            x, z, out, D, R, C, BLOCK_D=BLOCK_D
        )
        return out
