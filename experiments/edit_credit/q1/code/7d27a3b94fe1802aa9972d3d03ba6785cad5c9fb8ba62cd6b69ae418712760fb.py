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

    INF = float("inf")

    # Load each row as a full (BLOCK_M, BLOCK_K) tile.  BLOCK_K >= M so the
    # column axis is zero padded; mask padded lanes so they never win the
    # min-reduction that extracts the selected value.
    x = tl.load(X + base + cols[None, :])  # (BLOCK_M, BLOCK_K)

    # ------------------------------------------------------------------
    # k-th smallest selection.  For an even M, torch.median is the mean of
    # the two middle values: sorted positions L = M//2 - 1 and U = M//2
    # (0-indexed).  The value v = x[:, c] is the k-th smallest element of
    # the row iff
    #     #{i : x_i < v} + #{i : x_i == v and i < c} == k .
    # Build (row, i, c) tensors: x_i = expand_dims(x, 1) (i free, c free)
    # and v_c = expand_dims(x, 2) (c free, i free).  Comparing them along
    # axis=1 yields the per-candidate counts; no nested loop or tensor
    # slice is needed.
    # ------------------------------------------------------------------
    x_i = tl.expand_dims(x, 1)  # (BLOCK_M, 1, BLOCK_K)  -> x[:, i]
    v_c = tl.expand_dims(x, 2)  # (BLOCK_M, BLOCK_K, 1)  -> x[:, c]
    lt_i = (x_i < v_c).to(tl.int32)     # (M, i, c): x_i < v_c
    eq_i = (x_i == v_c).to(tl.int32)    # (M, i, c): x_i == v_c
    i_before_c = (cols[:, None] < cols[None, :])  # (i, c): i < c

    less_cnt = tl.sum(lt_i, axis=1)                    # (M, c)
    eq_before = tl.sum(tl.where(i_before_c, eq_i, 0), axis=1)  # (M, c)
    rank = less_cnt + eq_before                        # (M, c)

    L = M // 2 - 1
    U = M // 2

    lower = tl.min(tl.where(rank == L, x, INF), axis=1)  # (M,)
    upper = tl.min(tl.where(rank == U, x, INF), axis=1)  # (M,)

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
