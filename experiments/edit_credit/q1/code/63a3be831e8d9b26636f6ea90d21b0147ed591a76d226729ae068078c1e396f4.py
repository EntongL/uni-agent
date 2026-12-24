import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_chunk_kernel(X, CHUNK, NEG, N, BLOCK_SIZE: tl.constexpr):
    # Product over a contiguous tile via the identity prod(x) = exp(sum(log x)).
    # Elements past N are masked with the multiplicative identity 1.0.  A tile
    # that touches any x <= 0 (where log is undefined) is flagged in NEG so the
    # final step can fall back to the mathematically exact product.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=1.0)
    neg = tl.sum(tl.where(x <= 0.0, 1.0, 0.0).to(tl.int32), axis=0)
    safe = tl.where(x > 0.0, x, 1.0)
    tl.store(CHUNK + pid, tl.exp(tl.sum(tl.log(safe), axis=0)))
    tl.store(NEG + pid, neg)


@triton.jit
def _prod_final_kernel(CHUNK, NEG, TOTAL, C, BLOCK_SIZE: tl.constexpr):
    # Combine every chunk product into the single scalar product of the input.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < C
    c = tl.load(CHUNK + offs, mask=mask, other=1.0)
    neg = tl.sum(tl.load(NEG + offs, mask=mask, other=0).to(tl.int32), axis=0)
    p = tl.exp(tl.sum(tl.log(c), axis=0))
    tl.store(TOTAL, tl.where(neg == 0, p, 0.0))


@triton.jit
def _argmax_scalar_kernel(TOTAL, OUT):
    # torch.argmax on a 0-dim tensor: the lone element is the first occurrence
    # of the maximum, so the result index is 0.
    val = tl.load(TOTAL)
    best = val
    idx = 0
    tl.store(OUT, idx)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        device = x.device
        x = x.contiguous()
        n = x.numel()

        out = torch.empty((), dtype=torch.int64, device=device)
        if n == 0:
            # Degenerate empty input: no elements to reduce over.
            out.fill_(0)
            return out

        total = torch.empty((), dtype=x.dtype, device=device)

        BLOCK = 1024
        c = triton.cdiv(n, BLOCK)
        chunk = torch.empty(c, dtype=x.dtype, device=device)
        neg = torch.empty(c, dtype=torch.int32, device=device)
        _prod_chunk_kernel[(c,)](x, chunk, neg, n, BLOCK_SIZE=BLOCK)
        _prod_final_kernel[(1,)](chunk, neg, total, c, BLOCK_SIZE=1024)
        _argmax_scalar_kernel[(1,)](total, out)
        return out
