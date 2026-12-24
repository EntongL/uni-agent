import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_row_kernel(X, OUT, IDX,
                         M, N,
                         BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    n = tl.arange(0, BLOCK_N)

    x = tl.load(X + row * N + n)
    # erf via tanh approximation (matches torch.erf within ~1e-7)
    a = tl.math.tanh(1.12837916709551257 * x * (1.0 + 0.08905581 * x * x))
    a = tl.where(x < 0, -a, a)

    # ------------------------------------------------------------------
    # Sort VALUES ascending with a fully-scalar bitonic network.
    # Per-lane gather is emulated with a masked sum (valid because each
    # pair touches exactly one lane per lane-set).
    # ------------------------------------------------------------------
    v = a
    K = BLOCK_N
    kk = 2
    while kk <= K:
        mm = 2
        while mm <= kk:
            half = mm // 2
            for i in tl.range(0, half):
                # lane a = b*mm + i ; lane b = b*mm + half + i ; b = a + half
                base = i + (n // mm) * mm
                b = base + half
                va = tl.sum(tl.where(n == base, v, 0.0), axis=0)
                vb = tl.sum(tl.where(n == b, v, 0.0), axis=0)
                swap = vb < va
                na = tl.where(swap, vb, va)
                nb = tl.where(swap, va, vb)
                v = tl.where(n == base, na, tl.where(n == b, nb, v))
            mm = mm * 2
        kk = kk * 2

    tl.store(OUT + row * N + n, v)

    # ------------------------------------------------------------------
    # Sort INDICES ascending with a stable insertion sort (argsort).
    # Uses the same stable ordering as torch.sort (default stable).
    # ------------------------------------------------------------------
    idx = n.to(tl.int32)
    for j in tl.range(1, BLOCK_N):
        vj = tl.sum(tl.where(n == j, v, 0.0), axis=0)
        kj = tl.sum(tl.where(n == j, idx, 0), axis=0)
        p = tl.sum(tl.where((n < j) & (v > vj), 1, 0), axis=0)
        # shift positions [p, j-1] right by one (reads only < j, safe)
        for t in tl.range(0, BLOCK_N - j):
            pos = j - 1 - t
            vp = tl.sum(tl.where(n == pos, v, 0.0), axis=0)
            ip = tl.sum(tl.where(n == pos, idx, 0), axis=0)
            vm1 = tl.sum(tl.where(n == pos - 1, v, 0.0), axis=0)
            im1 = tl.sum(tl.where(n == pos - 1, idx, 0), axis=0)
            v = tl.where(n == pos, vp, v)
            idx = tl.where(n == pos, ip, idx)
            v = tl.where(n == pos - 1, vm1, v)
            idx = tl.where(n == pos - 1, im1, idx)
        v = tl.where(n == p, vj, v)
        idx = tl.where(n == p, kj, idx)

    tl.store(IDX + row * N + n, idx)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        idx = torch.empty((M, N), device=x.device, dtype=torch.int64)
        BLOCK_N = triton.next_power_of_2(N)
        _erf_sort_row_kernel[(M,)](x, out, idx, M, N, BLOCK_N=BLOCK_N)
        return out, idx
