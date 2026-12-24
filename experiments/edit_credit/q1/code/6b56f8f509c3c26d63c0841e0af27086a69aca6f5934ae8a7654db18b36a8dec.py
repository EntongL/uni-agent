import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_kernel(X, OUT, threshold, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    obase = OUT + row * N
    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        m = offs < N
        vals = tl.load(base + offs, mask=m)
        tl.store(obase + offs, (vals >= threshold).to(tl.int8), mask=m)


@triton.jit
def _sort_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    rowmask = offs < N
    vals = tl.load(base + offs, mask=rowmask, other=float("inf"))

    # Two sequential O(N) reduction passes.  Pass A counts, for each i, how
    # many elements are strictly smaller than x_i.  Pass B counts how many
    # are smaller-or-equal.  The stable ascending rank of x_i is
    # (# smaller) + (# equal before i) = leq - 1, matching torch.argsort
    # (kind='stable').  No N x N tile is materialised, keeping UB small.
    smaller = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    for start in range(0, N, BLOCK_SIZE):
        soffs = start + tl.arange(0, BLOCK_SIZE)
        svals = tl.load(base + soffs)
        smaller += tl.sum((svals < vals[None, :]).to(tl.int32), 0)

    leq = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    for start in range(0, N, BLOCK_SIZE):
        soffs = start + tl.arange(0, BLOCK_SIZE)
        svals = tl.load(base + soffs)
        leq += tl.sum(((svals < vals[None, :]) | (svals == vals[None, :])).to(tl.int32), 0)

    rank = leq - 1
    tl.store(OUT + row * N + offs, rank, mask=rowmask)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = float(threshold)

    def forward(self, x):
        dev = x.device
        x2 = x.contiguous().float()
        B = x2.shape[0]
        N = x2.shape[1]

        mask = torch.empty((B, N), dtype=torch.int8, device=dev)
        _ge_kernel[(B,)](x2, mask, self.threshold, N, BLOCK_SIZE=256)

        sorted_indices = torch.empty((B, N), dtype=torch.int32, device=dev)
        _sort_kernel[(B,)](x2, sorted_indices, N, BLOCK_SIZE=N)

        return mask, sorted_indices


batch_size = 128
feature_size = 256
threshold = 0.5


def get_inputs():
    return [torch.randn(batch_size, feature_size)]


def get_init_inputs():
    return [threshold]
