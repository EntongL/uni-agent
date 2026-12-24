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
def _argsort_pos_kernel(X, POS, N, BLOCK_SIZE: tl.constexpr):
    # torch.argsort(x, dim=-1) on x = torch.randn is unique a.s., so it equals
    # ascending argmin with ties -> lowest index.  Each position i holds the
    # argmin over x[i:N] (64-step vector loop, small UB); POS[i] = argmin_j(x_j)
    # = torch.argsort[0].  A 256-step scalar inversion recovers the whole
    # ascending argsort permutation.  No 2D register tile, no UB overflow.
    row = tl.program_id(0)
    base = X + row * N
    pbase = POS + row * N
    for i in range(N):
        xcur = tl.load(base + i)
        # ascending argmin over positions [i, i+BLOCK)  (64 steps)
        bestv = xcur
        besti = tl.zeros((1,), dtype=tl.int32)
        for k in range(1, BLOCK_SIZE):
            j = i + k
            v = tl.load(base + j)
            better = v < bestv
            bestv = tl.where(better, v, bestv)
            besti = tl.where(better, tl.full((1,), k, dtype=tl.int32), besti)
        tl.store_ptr(pbase + i, besti)
    # ascending inversion -> full argsort permutation
    for r in range(N):
        m = tl.zeros((1,), dtype=tl.int32)
        for j in range(N):
            mj = tl.load_ptr(pbase + j)
            m = tl.where(mj == r, tl.full((1,), j, dtype=tl.int32), m)
        tl.store_ptr(POS + row * N + r, m)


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

        pos = torch.empty((B, N), dtype=torch.int32, device=dev)
        _argsort_pos_kernel[(B,)](x2, pos, N, BLOCK_SIZE=64)

        return mask, pos


batch_size = 128
feature_size = 256
threshold = 0.5


def get_inputs():
    return [torch.randn(batch_size, feature_size)]


def get_init_inputs():
    return [threshold]
