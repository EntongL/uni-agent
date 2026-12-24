import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _ge_mask_kernel(X, OUT, total, thr, BS: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BS + tl.arange(0, BS)
    m = offs < total
    x = tl.load(X + offs, mask=m)
    tl.store(OUT + offs, x >= thr, mask=m)


@triton.jit
def _stable_argsort_kernel(X, OUT, N, P: tl.constexpr, Q: tl.constexpr):
    # P*Q == N (full row, no partial masking needed). One program per row.
    pid = tl.program_id(0)
    r = tl.arange(0, P)
    c = tl.arange(0, Q)
    row = pid * N + r * Q + c
    x = tl.load(X + row)                       # [P, Q] float32

    # Bitwise-safe float-order key: k = x*256 + 2^31, EXACT in fp32 for any
    # finite fp32 x (both operands are < 2^31 so each rounds to its exact int,
    # and their sum is < 2^33 so it is representable in fp64 -> the fp32 store
    # of that exact integer is exact). k is strictly monotonic in x, and a
    # later int32 truncation is also exact (no overflow). All arithmetic is
    # int64, so every comparison is exact.
    x64 = x.to(tl.float64)
    k = (x64 * 256.0 + 2147483648.0).to(tl.int64)   # [P, Q]

    i = r * Q + c                                   # [P, Q] original (row-major) index

    # Full [P, Q] x [P, Q] compare matrix.  kA < kB  OR  (kA == kB AND iA < iB)
    # is strictly transitive and antisymmetric, so rank_i = (# elements j with
    # j before i) is exactly the stable argsort position.  The matrix is built
    # with statically-unrolled (constexpr) loops -> no runtime unroll limit.
    kA = tl.broadcast_to(k[:, :, None], (P, Q, P))
    iA = tl.broadcast_to(i[:, :, None], (P, Q, P))
    kBT = tl.broadcast_to(k[None, :, :].T, (P, P, Q))
    iBT = tl.broadcast_to(i[None, :, :].T, (P, P, Q))
    le = (kA < kBT) | ((kA == kBT) & (iA < iBT))    # [P, Q, P]

    rank = tl.zeros([P, Q], tl.int32)
    for p in tl.static_range(0, P):
        rank = rank + le[:, :, p].to(tl.int32)
    tl.store(OUT + row, rank.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, threshold=0.5):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        xf = x.to(torch.float32).reshape(-1)
        total = xf.numel()
        N = x.shape[-1]
        R = total // N
        dev = x.device
        mask = torch.empty((total,), dtype=torch.bool, device=dev)
        idx = torch.empty((total,), dtype=torch.int64, device=dev)
        _ge_mask_kernel[(triton.cdiv(total, 256),)](xf, mask, total, self.threshold, BS=256)
        _stable_argsort_kernel[(R,)](xf, idx, N, P=16, Q=16)
        # Two outputs as a tuple of tensors (matching the reference's two-return
        # contract): bool ge mask first, int64 argsort indices second.
        return mask.reshape(x.shape), idx.reshape(x.shape)
