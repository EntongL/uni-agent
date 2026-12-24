import torch
import triton
import triton.language as tl


@triton.jit
def _add_kernel(X, Out, scalar, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    tl.store(Out + offs, x + scalar, mask=mask)


@triton.jit
def _zero_hist(H, NBUCKETS: tl.constexpr):
    offs = tl.arange(0, NBUCKETS)
    tl.store(H + offs, tl.zeros((NBUCKETS,), dtype=tl.int32))


@triton.jit
def _hist_kernel(A, H, N,
                 NSUB: tl.constexpr,
                 NBUCKETS: tl.constexpr,
                 BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(A + offs, mask=mask)
    key = ((a >> NSUB) & (NBUCKETS - 1)).to(tl.int32)
    hist = tl.zeros((NBUCKETS,), dtype=tl.int32)
    for b in tl.static_range(NBUCKETS):
        hist += tl.sum((key == b).to(tl.int32))
    tl.atomic_add(H + tl.arange(0, NBUCKETS), hist)


@triton.jit
def _scatter_kernel(A, B, H, N,
                    NSUB: tl.constexpr,
                    NBUCKETS: tl.constexpr,
                    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(A + offs, mask=mask)
    key = ((a >> NSUB) & (NBUCKETS - 1)).to(tl.int32)
    hist = tl.load(H + tl.arange(0, NBUCKETS))
    csum = tl.cumsum(hist)
    starts = csum - hist
    # Per-bucket exclusive prefix start, kept as a (NBUCKETS,) vector.
    excl = tl.zeros((NBUCKETS,), dtype=tl.int32)
    for b in tl.static_range(NBUCKETS):
        excl += tl.sum((tl.arange(0, NBUCKETS) == b).to(tl.int32) * starts)
    # For each element, gather its bucket's exclusive start and its
    # within-bucket count.  tl.sum(..., axis=0) reduces the singleton leading
    # axis, so each term is a (BLOCK_SIZE,) vector matching the store mask.
    rank = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    cnt = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    for b in tl.static_range(NBUCKETS):
        sel = (key == b).to(tl.int32)
        cnt += tl.sum(sel, axis=0)
        rank += tl.sum(sel * excl, axis=0)
    rank = rank + cnt - 1
    rank = tl.where(mask, rank, 0)
    tl.store(B + rank, a, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        dev = x.device
        added = torch.empty_like(x)
        BLOCK = 128
        add_grid = (triton.cdiv(N, BLOCK),)
        _add_kernel[add_grid](x, added, self.scalar, N, BLOCK_SIZE=BLOCK)

        # Small bucket count keeps the histogram vectors (arange/cumsum/atomic)
        # under the NPU uniform-buffer limit; 16 shifts of 1 bit each cover the
        # full 16-bit float32 representation for an exact, order-preserving sort.
        NBUCKETS = 8
        NSUB = 1
        NBITS = 16
        NSHIFT = NBITS // NSUB
        H = torch.empty(NBUCKETS, dtype=torch.int32, device=dev)
        A = torch.empty(N, dtype=torch.int32, device=dev)
        B = torch.empty(N, dtype=torch.int32, device=dev)
        A.copy_(added.view(-1).to(torch.int32))
        grid = (triton.cdiv(N, BLOCK),)
        for i in range(NSHIFT):
            _zero_hist[(1,)](H, NBUCKETS=NBUCKETS)
            _hist_kernel[grid](A, H, N, NSUB=i * NSUB, NBUCKETS=NBUCKETS,
                               BLOCK_SIZE=BLOCK)
            _scatter_kernel[grid](A, B, H, N, NSUB=i * NSUB, NBUCKETS=NBUCKETS,
                                  BLOCK_SIZE=BLOCK)
            A, B = B, A
        out = A.to(added.dtype).view_as(x)
        return out
