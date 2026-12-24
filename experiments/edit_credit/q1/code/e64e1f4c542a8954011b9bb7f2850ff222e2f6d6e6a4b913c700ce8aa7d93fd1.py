import torch
import triton
import triton.language as tl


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
    # k-th smallest selection (no nested loop, no tensor slice).
    #
    # For an even M, torch.median is the mean of the two middle values, the
    # sorted positions L = M//2 - 1 and U = M//2 (0-indexed).  A value v =
    # x[:, c] is the k-th smallest element of the row iff
    #     #{i : x_i < v} + #{i : x_i == v and i < c} == k .
    #
    # The original candidate tried to express x[:, L] (the k-th-smallest
    # candidate) with a Python slice, which Triton cannot compile.  We
    # instead gather x[:, k] with a masked sum and keep every other op as a
    # (BLOCK_M, BLOCK_K) tensor reduced over axis=1 -- bounded shared memory.
    # ------------------------------------------------------------------
    c_lt = cols[None, :] < M  # (1, BLOCK_K) valid real columns

    # ---- lower-middle value, k = L ----
    L = M // 2 - 1
    xL = tl.sum(tl.where(cols[None, :] == L, x, 0.0), axis=1)  # (BLOCK_M,)
    lt_L = (x < xL[:, None]).to(tl.int32) & c_lt  # (M, K): x_i < x_L
    le_L = (x <= xL[:, None]).to(tl.int32) & c_lt  # (M, K): x_i <= x_L
    less_L = tl.sum(lt_L, axis=1)          # (M,) # {i : x_i < x_L}
    eq_before_L = tl.sum(tl.where(cols[None, :] < L, le_L - lt_L, 0), axis=1)
    lower = tl.min(tl.where((less_L + eq_before_L) == L, x, INF), axis=1)

    # ---- upper-middle value, k = U ----
    U = M // 2
    xU = tl.sum(tl.where(cols[None, :] == U, x, 0.0), axis=1)  # (BLOCK_M,)
    lt_U = (x < xU[:, None]).to(tl.int32) & c_lt
    le_U = (x <= xU[:, None]).to(tl.int32) & c_lt
    less_U = tl.sum(lt_U, axis=1)
    eq_before_U = tl.sum(tl.where(cols[None, :] < U, le_U - lt_U, 0), axis=1)
    upper = tl.min(tl.where((less_U + eq_before_U) == U, x, INF), axis=1)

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
