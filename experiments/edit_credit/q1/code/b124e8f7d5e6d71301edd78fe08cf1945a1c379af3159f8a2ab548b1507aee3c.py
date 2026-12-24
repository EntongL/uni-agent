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
    idx32 = offs.to(tl.int32)
    x = tl.load(X + row * N + offs)
    xf = x.to(tl.float32)
    xnf = (x != x) | (x == float('inf')) | (x == -float('inf'))
    xgt = ((x > threshold) & (not xnf))
    xge = ((x >= threshold) & (not xnf))

    # Bit-exact stable ascending order (matches torch.argsort, NaN last) via (class, order, idx):
    #   ge-thr finite -> class 0, order =  x  (idx-stable)
    #   lt-thr finite -> class 1, order = -x  (idx-stable)
    #   +inf          -> class 2 ; -inf -> class 3 ; NaN -> class 4   (all order 0, idx-stable)
    cls = tl.where(xnf,
                   tl.where(xf == float('inf'), 2, tl.where(xf == -float('inf'), 3, 4)),
                   tl.where(xgt, 0, 1)).to(tl.int32)
    ordn = tl.where(xnf, 0, tl.where(xge, xf, -xf)).to(tl.int32) & 0x7FFFFFFF

    # Ascending bitonic network producing the permutation vector P (P[p] = original idx of p-th smallest).
    P = idx32
    for s in tl.static_range(2, BLOCK_SIZE + 1, 2):
        for d in tl.static_range(s // 2, 0, -1):
            j = tl.maximum(idx32 - d, 0)
            P2 = tl.reshape(tl.trans(tl.reshape(P, (BLOCK_SIZE // 2, 2))), (BLOCK_SIZE,))
            P2 = tl.where((idx32 // s) % 2 == 0, P2, (BLOCK_SIZE - 1) - P2)
            a = P
            b = tl.gather(P2, j, axis=0)
            ca = tl.gather(cls, a, axis=0)
            cb = tl.gather(cls, b, axis=0)
            oa = tl.gather(ordn, a, axis=0)
            ob = tl.gather(ordn, b, axis=0)
            lt = (ca < cb) | ((ca == cb) & (oa < ob)) | ((ca == cb) & (oa == ob) & (a < b))
            P = tl.where(lt, a, b)
    P = tl.reshape(tl.trans(tl.reshape(P, (BLOCK_SIZE // 2, 2))), (BLOCK_SIZE,))

    # Invert: rank[orig] = sorted position (per-position in-register count, no full matrix).
    rank = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    for p in tl.static_range(0, BLOCK_SIZE):
        pos = tl.sum(tl.where(P == float(p), 1, 0))
        rank += tl.where(P == float(p), pos, 0)
    tl.store(OUT + row * N + offs, rank)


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
