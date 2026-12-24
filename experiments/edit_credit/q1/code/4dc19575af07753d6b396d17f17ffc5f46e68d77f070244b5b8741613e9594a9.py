import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_kernel(X, MASK, threshold, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + row * N + offs)
    tl.store(MASK + row * N + offs, x >= threshold)


@triton.jit
def _argsort_kernel(X, OUT, threshold, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + row * N + offs)
    xgf = (x >= threshold).to(tl.float32)
    isnan = (x != x).to(tl.float32)
    BIG = 2.0
    eps = 0.5
    # Key reproducing torch.argsort ascending, stable, NaN last.
    key = (1.0 - isnan) * BIG + xgf * x + (1.0 - xgf) * BIG + (1.0 - xgf) * (offs.to(tl.float32) * eps)
    # Stable rank of each element = number of elements that sort before it.
    rank = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for j in tl.range(0, BLOCK_SIZE):
        cj = tl.sum(tl.where(offs == j, key, 0.0))
        lt = tl.sum(tl.where(key < cj, 1.0, 0.0))
        tie = tl.sum(tl.where((key == cj) & (offs.to(tl.float32) < float(j)), 1.0, 0.0))
        rank += tl.where(key == cj, lt + tie, 0.0)
    tl.store(OUT + row * N + offs, rank.to(tl.int32))


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = float(threshold)

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[-1]
        row = x.numel() // N
        BLOCK = triton.next_power_of_2(N)

        mask = torch.empty_like(x, dtype=torch.bool)
        sorted_indices = torch.empty_like(x, dtype=torch.int32)

        _ge_kernel[(row,)](x, mask, self.threshold, N, BLOCK_SIZE=BLOCK)
        _argsort_kernel[(row,)](x, sorted_indices, self.threshold, N, BLOCK_SIZE=BLOCK)

        return mask, sorted_indices
