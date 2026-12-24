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
def _radix_sort_kernel(X, Out, N,
                       BLOCK_SIZE: tl.constexpr,
                       NBITS: tl.constexpr,
                       NBUCKETS: tl.constexpr):
    # 16-bit radix sort (two passes) with in-register counting sort -> ascending.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=float("-inf"))

    for pass_i in tl.static_range(2):
        sh = pass_i * NBITS
        key = (x.to(tl.uint32, bitcast=True) >> sh).to(tl.int32)

        # in-register counting sort for this pass
        hist = tl.zeros((NBUCKETS,), dtype=tl.int32)
        for b in tl.static_range(NBUCKETS):
            hist += tl.sum((key == b).to(tl.int32))
        csum = tl.cumsum(hist)
        starts = csum - hist
        csum_shift = csum + tl.arange(0, NBUCKETS) - NBUCKETS  # exclusive prefix per bucket
        cnt = tl.zeros((NBUCKETS,), dtype=tl.int32)
        for b in tl.static_range(NBUCKETS):
            cnt += tl.sum((key == b).to(tl.int32))
        within = cnt - 1
        idx = starts + within
        idx = tl.where(mask, idx, 0)

        # gather values by idx (each idx is a unique permutation of 0..N-1)
        v = tl.load(X + idx)
        v = tl.where(mask, v, float("-inf"))
        # scatter v into the correct output slot: rank = csum_shift[key] + within
        rank = csum_shift[key] + within
        rank = tl.where(mask, rank, 0)
        x = tl.where(offs == rank, v, x)

    tl.store(Out + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        N = x.numel()
        x = x.contiguous()
        added = torch.empty_like(x)
        out = torch.empty_like(x)
        BLOCK = 64
        add_grid = (triton.cdiv(N, BLOCK),)
        _add_kernel[add_grid](x, added, self.scalar, N, BLOCK_SIZE=BLOCK)
        _radix_sort_kernel[(1,)](added, out, N, BLOCK_SIZE=BLOCK,
                                 NBITS=16, NBUCKETS=65536)
        return out
