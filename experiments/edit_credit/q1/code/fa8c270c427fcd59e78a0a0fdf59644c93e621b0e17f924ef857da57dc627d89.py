import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Elementwise mask kernel:  mask = x >= threshold   (identical to torch.ge)
# ---------------------------------------------------------------------------
@triton.jit
def _ge_mask_kernel(X, Thr, OUT, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(X + offs, mask=mask, other=0.0)
    thr = tl.load(Thr)
    res = x >= thr
    tl.store(OUT + offs, res, mask=mask)


# ---------------------------------------------------------------------------
# Stable argsort of the last (flat) dim via counting sort.
#
#   For every ordered pair (i, j):  x_j is "before" x_i in a STABLE ascending
#   sort  <=>  (x_j < x_i)  OR  (x_j == x_i AND j < i).
#   rank_i = #{j : x_j < x_i} + #{j < i : x_j == x_i}
#
#   With all values distinct the ranks are exactly 0..n-1 and out[rank_i]=i,
#   i.e. out[k] is the k-th element of torch.argsort(x, stable=True).
#   Ties are resolved stably (earlier index first).  NaNs are mapped to +inf
#   so they sort last, stable (torch argsort treats NaN as the largest value).
#
#   Only portable Triton ops are used (load/store/arange/where); no
#   sort/topk/gather/histogram intrinsics and no per-row tl.sum reduction.
#   Each i-row is computed by ONE program (grid over (rows, i-tiles)); the
#   per-row result is a 1-D vector accumulated over full j-tiles.
# ---------------------------------------------------------------------------
@triton.jit
def _argsort_kernel(X, OUT, stride_r, N,
                    BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr):
    r = tl.program_id(0)
    it = tl.program_id(1)
    base = r * stride_r

    ii = it * BLOCK_I + tl.arange(0, BLOCK_I)
    mi = ii < N
    xi = tl.load(X + base + ii, mask=mi, other=0.0)
    xi = tl.where(xi == xi, xi, float("inf"))     # NaN -> +inf  (stable, last)

    lt = tl.zeros((BLOCK_I,), tl.int32)
    eq = tl.zeros((BLOCK_I,), tl.int32)
    for j in range(0, N, BLOCK_J):
        jj = j + tl.arange(0, BLOCK_J)
        mj = jj < N
        xj = tl.load(X + base + jj, mask=mj, other=0.0)
        xj = tl.where(xj == xj, xj, float("inf"))

        lt = lt + tl.sum(tl.where(xj[:, None] < xi[None, :], 1, 0), 1)
        eq = eq + tl.sum(tl.where((xj[:, None] == xi[None, :]) & (jj[:, None] < ii[None, :]), 1, 0), 1)

    rank = lt + eq
    tl.store(OUT + base + rank, ii, mask=mi)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        dev = x.device
        orig_shape = x.shape
        x_flat = x.reshape(-1)
        n_elem = x_flat.numel()

        thr = torch.tensor(float(self.threshold), dtype=x.dtype, device=dev)

        mask = torch.empty(n_elem, dtype=torch.bool, device=dev)
        BLOCK_EW = 1024
        _ge_mask_kernel[(triton.cdiv(n_elem, BLOCK_EW),)](x_flat, thr, mask, n_elem, BLOCK_EW)

        N = orig_shape[-1]
        rows = n_elem // N
        sorted_indices = torch.empty(n_elem, dtype=torch.int64, device=dev)
        BLOCK_I = 16
        BLOCK_J = 64
        grid = (rows, triton.cdiv(N, BLOCK_I))
        _argsort_kernel[grid](x_flat, sorted_indices, N, N,
                              BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J, num_warps=4)

        return mask.reshape(orig_shape), sorted_indices.reshape(orig_shape)
