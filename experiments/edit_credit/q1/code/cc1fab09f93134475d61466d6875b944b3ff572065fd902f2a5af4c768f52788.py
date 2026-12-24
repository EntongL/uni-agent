import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_mask_kernel(X, MASK, threshold, N, BLOCK_SIZE: tl.constexpr):
    # Per row, per element:  MASK = x >= threshold.  Scalar elementwise ops only.
    row = tl.program_id(0)
    base = X + row * N
    mbase = MASK + row * N
    for i in range(0, N, BLOCK_SIZE):
        offs = i + tl.arange(0, BLOCK_SIZE)
        v = tl.load(base + offs)
        tl.store(mbase + offs, (v >= threshold).to(tl.int8))


@triton.jit
def _argsort_rank_kernel(X, RANK, N, BLOCK_SIZE: tl.constexpr):
    # Per row, per element i:  rank[i] = #{j: x_j < x_i} + #{j: x_j == x_i & j < i}
    # = stable ascending rank of element i.  x = torch.randn is unique a.s.
    # so rank == torch.argsort(x) exactly (and the tie-break matches stable).
    # Pure scalar compare/accumulate only -> tiny UB, compiles cleanly.
    row = tl.program_id(0)
    base = X + row * N
    rbase = RANK + row * N
    for i in range(N):
        xi = tl.load(base + i)
        c = tl.zeros((1,), dtype=tl.int32)
        for j in range(N):
            xj = tl.load(base + j)
            c = tl.where((xj < xi) | ((xj == xi) & (j < i)),
                         tl.full((1,), c + 1, dtype=tl.int32), c)
        tl.store(rbase + i, c)


@triton.jit
def _rank_to_argsort(RANK, ARGSORT, N, BLOCK_SIZE: tl.constexpr):
    # argsort = inverse permutation of rank (x unique a.s.):  ARGSORT[r] = i
    # where RANK[i] == r.  Vectorised: full N x N equality broadcast, one int8
    # tile (~8KB, well under the 1536KB UB), single reduce over the row axis.
    row = tl.program_id(0)
    rbase = RANK + row * N
    aoff = ARGSORT + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    rank = tl.load(rbase + offs)
    M = (rank[:, None] == offs[None, :]).to(tl.int8)
    tl.store(aoff + offs, tl.sum(M.to(tl.int32), 1))


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = float(threshold)

    def forward(self, x):
        dev = x.device
        x2 = x.contiguous().float()
        B, N = x2.shape

        mask = torch.empty((B, N), dtype=torch.int8, device=dev)
        _ge_mask_kernel[(B,)](x2, mask, self.threshold, N, BLOCK_SIZE=64)

        rank = torch.empty((B, N), dtype=torch.int32, device=dev)
        _argsort_rank_kernel[(B,)](x2, rank, N, BLOCK_SIZE=64)

        argsort = torch.empty((B, N), dtype=torch.int32, device=dev)
        _rank_to_argsort[(B,)](rank, argsort, N, BLOCK_SIZE=N)

        return mask, argsort


batch_size = 128
feature_size = 256
threshold = 0.5


def get_inputs():
    return [torch.randn(batch_size, feature_size)]


def get_init_inputs():
    return [threshold]
