import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Kernel 1: fused  Linear(x) -> tanh   (elementwise GEMM, no tl.dot)
#   y[b, o] = tanh( sum_k x[b, k] * W[o, k] + bias[o] )
# ---------------------------------------------------------------------------
@triton.jit
def _linear_tanh_kernel(X, W, B, Y,
                        M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BK)):
        kmask = offs_k < K
        x = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & kmask[None, :], other=0.0)
        w = tl.load(W + offs_n[:, None] * K + offs_k[None, :],
                    mask=mask_n[:, None] & kmask[None, :], other=0.0)
        acc += tl.sum(x[:, None, :] * w[None, :, :], axis=2)
        offs_k += BK
    b = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc += b[None, :]
    y = tl.math.tanh(acc)
    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], y,
             mask=mask_m[:, None] & mask_n[None, :])


# ---------------------------------------------------------------------------
# Radix-sort kernels (in-place, STABLE -> matches torch.sort default).
# Sorts a flat 1-D float32 tensor by interpreting bits as unsigned 32-bit keys.
# No atomics: per-block digit histograms + a global exclusive prefix.
#
# IMPORTANT: the histogram "bucket" tensor (BKC) has one column per element of
# the per-program tile, i.e. NB == TILE.  All three kernels below therefore use
# the SAME (TILE, NB) shape with NB == TILE so that the per-digit count tensor
# and the per-element store/rank vectors are both (TILE,) and broadcast cleanly.
# ---------------------------------------------------------------------------
@triton.jit
def _radix_hist_kernel(X, BKC, n,
                       TILE: tl.constexpr, NB: tl.constexpr, DIGIT: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * TILE
    offs = base + tl.arange(0, TILE)
    mask = offs < n
    x = tl.load(X + offs, mask=mask, other=0.0)
    bits = x.to(tl.int32, bitcast=True)
    if DIGIT == 0:
        key = (bits >> 24) & 0xFF
    elif DIGIT == 1:
        key = (bits >> 16) & 0xFF
    elif DIGIT == 2:
        key = (bits >> 8) & 0xFF
    else:
        key = bits & 0xFF
    b = tl.arange(0, NB)
    cnt = tl.sum(tl.where(b[:, None] == key[None, :], 1, 0), axis=1)
    tl.store(BKC + pid * NB + b, cnt)


@triton.jit
def _radix_prefix_kernel(BKC, PREFIX,
                         NB: tl.constexpr, NBLK: tl.constexpr):
    b = tl.arange(0, NB)
    mat = tl.load(BKC + tl.arange(0, NBLK)[:, None] * NB + b[None, :])
    c = tl.sum(mat, axis=0)
    incl = tl.cumsum(c)
    tl.store(PREFIX + b, incl - c)
    total = tl.sum(c)
    blk = tl.arange(0, NBLK)
    blkexcl = total - tl.cumsum(tl.sum(tl.load(BKC + blk[:, None] * NB + b[None, :]), axis=0))
    tl.store(PREFIX + NB + blk, blkexcl)


@triton.jit
def _radix_scatter_kernel(X, Y, BKC, CUR,
                          n, nblk,
                          TILE: tl.constexpr, NB: tl.constexpr, DIGIT: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * TILE
    offs = base + tl.arange(0, TILE)
    mask = offs < n
    x = tl.load(X + offs, mask=mask, other=0.0)
    bits = x.to(tl.int32, bitcast=True)
    if DIGIT == 0:
        key = (bits >> 24) & 0xFF
    elif DIGIT == 1:
        key = (bits >> 16) & 0xFF
    elif DIGIT == 2:
        key = (bits >> 8) & 0xFF
    else:
        key = bits & 0xFF
    b = tl.arange(0, NB)
    cnt = tl.sum(tl.where(key[:, None] == b[None, :], 1, 0), axis=0)
    rk = tl.cumsum(cnt) - cnt
    baseb = tl.load(CUR + pid)
    tl.store(Y + baseb + rk, x, mask=mask)


# ---------------------------------------------------------------------------
def _radix_sort(x, n):
    """Ascending sort of a 1-D float32 tensor (stable) via radix sort."""
    y = x.clone()
    TILE = 256
    nb = TILE                       # histogram columns == tile width (see header)
    nblk = triton.cdiv(n, TILE)
    bkc = torch.zeros((nblk, nb), dtype=torch.int32, device=x.device)
    prefix = torch.zeros(nb + nblk, dtype=torch.int32, device=x.device)
    for digit in range(4):
        bkc.zero_()
        _radix_hist_kernel[(nblk,)](x, bkc, n, TILE=TILE, NB=nb, DIGIT=digit)
        _radix_prefix_kernel[(1,)](bkc, prefix, NB=nb, NBLK=nblk)
        _radix_scatter_kernel[(nblk,)](x, y, bkc, prefix[nb:], n, nblk,
                                       TILE=TILE, NB=nb, DIGIT=digit)
        x, y = y, x
    return x


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        W = self.linear.weight
        bias = self.linear.bias
        M, K = x.shape
        N = self.out_features
        x2d = x.contiguous()
        y = torch.empty((M, N), dtype=x2d.dtype, device=x2d.device)
        BM, BN, BK = 16, 16, 32
        _linear_tanh_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x2d, W, bias, y, M, N, K, BM=BM, BN=BN, BK=BK)
        flat = y.reshape(-1)
        return _radix_sort(flat, flat.numel())
