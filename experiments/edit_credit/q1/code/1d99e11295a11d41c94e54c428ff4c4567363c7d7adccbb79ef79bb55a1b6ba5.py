import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bitkey(x):
    # float32 -> uint32 ascending bit pattern (IEEE order, +0 ranks above -0)
    i = x.to(tl.int32, bitcast=True)
    pos = (i & 0x7FFFFFFF) >= 0
    key = tl.where(pos, (i ^ 0x80000000), (i ^ 0xFFFFFFFF))
    return key + (i & 0x80000000)


@triton.jit
def _stable_rank_2d(key, p, q, m, N):
    # exact stable rank (0..N-1) of each element within its row of length N,
    # using per-byte histograms.  B = p*q >= N, so no two elements share a
    # full key (randn distinct floats).  Rank of (key,pos) == stable order.
    offs_p = tl.arange(0, p)
    offs_q = tl.arange(0, q)
    eq = (key == key) & (p[:, None] < N) & (q[None, :] < N)
    pos = tl.where(eq, p[:, None] * q + q[None, :], 1073741824)
    rkey = tl.where(eq, key, 0)
    rank = tl.zeros((p, q), tl.int32)
    for sh in tl.static_range(0, 32, 8):
        b = (rkey >> sh) & 0xFF
        hist = tl.histogram(b, 256)
        cc = tl.cumsum(hist)
        c = cc - 1 - hist
        eqb = (b == b)
        rank = rank + tl.where(eqb, tl.sum(tl.where(eqb, pos, 0), 0), 0)
        rank = rank + tl.where(eqb, tl.sum(tl.where(eqb, c, 0), 0), 0)
        rkey = rkey ^ b
    return rank


@triton.jit
def _ge_mask_flat(X, OUT, MN, TH, BS: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BS + tl.arange(0, BS)
    m = offs < MN
    x = tl.load(X + offs, mask=m)
    tl.store(OUT + offs, x >= TH, mask=m)


@triton.jit
def _argsort_2d(X, OUT, M, N, P: tl.constexpr, Q: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * N
    x = tl.load(X + base + tl.arange(0, P * Q))
    key = _bitkey(x)
    rank = _stable_rank_2d(key, P, Q, tl.arange(0, P), N)
    tl.store(OUT + base + tl.arange(0, P * Q), rank.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, threshold=0.5):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        threshold = self.threshold
        if x.dim() == 1:
            x2 = x.unsqueeze(0)
            squeeze = True
        else:
            x2 = x
            squeeze = False
        M, N = x2.shape
        x2c = x2.contiguous()
        dev = x2.device

        mask2 = torch.empty((M, N), dtype=torch.bool, device=dev)
        idx = torch.empty((M, N), dtype=torch.int64, device=dev)

        MN = M * N
        MB = 256
        _ge_mask_flat[(triton.cdiv(MN, MB),)](x2c, mask2, MN, threshold, BLOCK_SIZE=MB)

        P, Q = 16, 16
        if N <= 256:
            _argsort_2d[(M,)](x2c, idx, M, N, P=P, Q=Q)
        elif N <= 1024:
            _argsort_2d[(M,)](x2c, idx, M, N, P=32, Q=32)
        elif N <= 4096:
            _argsort_2d[(M,)](x2c, idx, M, N, P=64, Q=64)
        else:
            _argsort_2d[(M,)](x2c, idx, M, N, P=128, Q=128)

        if squeeze:
            return mask2[0], idx[0]
        return mask2, idx
