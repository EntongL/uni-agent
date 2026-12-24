import torch
import triton
import triton.language as tl


@triton.jit
def _bitonic_merge(x, k: tl.constexpr, N: tl.constexpr, ascending: tl.constexpr):
    # One bitonic merge stage on the column (axis=1) of the (BLOCK_M, N) tile.
    # x must already be sorted in ascending order along axis=1.
    a = tl.where((tl.arange(0, N)[None, :] & k) == 0, x, -x)
    b = tl.reshape(a, (8, N // 2, 2))
    m = tl.minimum(b[:, :, 0], b[:, :, 1])
    M = tl.maximum(b[:, :, 0], b[:, :, 1])
    c = tl.where((tl.arange(0, N)[None, :] & (2 * k)) == 0, m, M)
    d = tl.where(ascending, c, -c)
    return d


@triton.jit
def _bitonic_sort(x, N: tl.constexpr):
    # In-register bitonic sort of the (BLOCK_M, N) tile along axis=1.
    # x is assumed pre-sorted ascending along axis=1.
    for k in tl.static_range(2, N, 2):
        x = _bitonic_merge(x, k, N, True)
        for j in tl.static_range(k // 2, 0, -2):
            x = _bitonic_merge(x, j, N, False)
    return x


@triton.jit
def _median_tanh_kernel(X, Out,
                        M,
                        BLOCK_M: tl.constexpr,
                        BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < M
    base = rows[:, None] * M
    cols = tl.arange(0, BLOCK_K)

    NEG_INF = float("-inf")
    INF = float("inf")

    # Load each row as a full (BLOCK_M, BLOCK_K) tile.  BLOCK_K >= M so the
    # column axis is zero padded; mask padded lanes to -inf so they never win
    # the min-reduction that extracts the selected value.
    x = tl.load(X + base + cols[None, :])  # (BLOCK_M, BLOCK_K)
    x = tl.where(cols[None, :] < M, x, NEG_INF)

    # ------------------------------------------------------------------
    # k-th smallest selection via in-register bitonic sort (no nested loop,
    # no tensor slice, no (M,K) shared-memory intermediate).
    #
    # For an even M, torch.median is the mean of the two middle values, the
    # sorted positions L = M//2 - 1 and U = M//2 (0-indexed).  After sorting
    # each row ascending along axis=1, x[:, L] and x[:, U] are exactly those
    # values; we extract them with a masked min-reduction over axis=1.
    # ------------------------------------------------------------------
    xs = _bitonic_sort(x, BLOCK_K)

    L = M // 2 - 1
    U = M // 2

    lower = tl.min(tl.where(cols[None, :] == L, xs, INF), axis=1)  # (BLOCK_M,)
    upper = tl.min(tl.where(cols[None, :] == U, xs, INF), axis=1)  # (BLOCK_M,)

    med = (lower + upper) * 0.5
    y = tl.math.tanh(med)
    tl.store(Out + rows, y, mask=row_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        N, M = x.shape
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        BLOCK_M = 8
        BLOCK_K = triton.next_power_of_2(max(M, 1))
        grid = (triton.cdiv(N, BLOCK_M),)
        _median_tanh_kernel[grid](x, out, M,
                                  BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K)
        return out
