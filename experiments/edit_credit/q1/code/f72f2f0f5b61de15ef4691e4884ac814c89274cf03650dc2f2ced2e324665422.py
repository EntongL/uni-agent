import torch
import triton
import triton.language as tl


@triton.jit
def _sin_kernel(IN, OUT, numel, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    v = tl.load(IN + offs, mask=mask)
    tl.store(OUT + offs, tl.sin(v.to(tl.float32)), mask=mask)


@triton.jit
def _argsort_sin_kernel(X, OUT, R, C, D, block_size: tl.constexpr):
    # Stable ascending argsort of X along the contiguous inner axis (length C)
    # of the (R, C, D) layout, then sin.  Each program handles one 1-D line.
    #
    # rank[i] = #{ j : x[j] < x[i] or (x[j] == x[i] and j < i) }
    # out[i]  = sin(rank[i])
    #
    # The rank is accumulated over a scalar slice per j so no NxN comparison
    # matrix is ever materialized (avoids shared-memory / UB overflow).
    pid = tl.program_id(0)
    base = pid * C * D
    offs = tl.arange(0, block_size)
    m = offs < C
    x = tl.load(X + base + offs * D, mask=m)
    xf = x.to(tl.float32)
    idx = offs.to(tl.int32)
    rank = tl.zeros((block_size,), tl.int32)
    for j in range(0, block_size):
        xj = tl.sum(tl.where(offs == j, xf, 0.0))
        less = (xj < xf)
        eq = (xj == xf) & (j < idx)
        rank += (less | eq).to(tl.int32)
    tl.store(OUT + base + offs * D, tl.sin(rank.to(tl.float32)), mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        ax = self.input_size
        nd = x.dim()
        # Fast Triton path: argsort axis is the last (contiguous) dimension.
        # This is the reference shape (64, 128) with input_size=1 (dim-1).
        if ax == nd - 1:
            x = x.contiguous()
            shape = x.shape
            C = shape[-1]
            R = x.numel() // C
            flat = x.reshape(R, C, 1)
            out = torch.empty_like(flat)
            block_size = triton.next_power_of_2(C)
            _argsort_sin_kernel[(R * C,)](flat, out, R, C, 1, block_size=block_size)
            return out.reshape(shape)
        # Correct fallback for any other axis: stable argsort via torch, then a
        # real Triton elementwise sin over the integer index tensor.
        idx = torch.argsort(x, dim=ax)
        out = torch.empty_like(idx, dtype=x.dtype)
        numel = idx.numel()
        BLOCK_SIZE = 1024
        _sin_kernel[(triton.cdiv(numel, BLOCK_SIZE),)](
            idx.reshape(-1), out.reshape(-1), numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
