import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_chunk_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    # Each program multiplies a contiguous tile of X (size BLOCK_SIZE) and
    # stores the tile product into OUT[pid].  Elements past N are masked with
    # multiplicative identity 1 so they do not affect the product.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=1.0)
    p = tl.prod(x, axis=0)
    tl.store(OUT + pid, p)


@triton.jit
def _prod_final_kernel(CHUNK, TOTAL, C, BLOCK_SIZE: tl.constexpr):
    # Multiply every chunk product into the single scalar product of the input.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < C
    c = tl.load(CHUNK + offs, mask=mask, other=1.0)
    p = tl.prod(c, axis=0)
    tl.store(TOTAL, p)


@triton.jit
def _argmax_scalar_kernel(TOTAL, OUT):
    # torch.argmax on a 0-dim tensor: a single element has the first (and only)
    # occurrence of the maximum, so the result index is 0.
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
        _prod_chunk_kernel[(c,)](x, chunk, n, BLOCK_SIZE=BLOCK)
        _prod_final_kernel[(1,)](chunk, total, c, BLOCK_SIZE=1024)
        _argmax_scalar_kernel[(1,)](total, out)
        return out
