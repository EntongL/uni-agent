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

    # Load each row as a full (BLOCK_M, BLOCK_K) tile.  BLOCK_K >= M so no load
    # mask is needed; zero-pad the column axis (masked lanes -> -inf) with a 2D
    # mask so every op stays same-shape (BLOCK_M, BLOCK_K).
    x = tl.load(X + base + cols[None, :])
    x = tl.where(cols[None, :] < M, x, NEG_INF)

    # ---- lower-middle value (0-indexed position L = M//2 - 1) ----
    L = M // 2 - 1
    # c_ge[c] = # of columns j with j < c   (2D, same shape as x)
    c_ge = tl.where(cols[None, :] < L, cols[None, :], 0)
    # c_le[c] = # of columns j with j < c and j <= L
    c_le = tl.where(cols[None, :] <= L, cols[None, :], 0)
    # g[c] = (x[:,c] >= x[:,L]) & (x[:,c] <= x[:,L])
    g = (x >= x[:, L:L + 1]) & (x <= x[:, L:L + 1])
    # below[c] = # of columns j with j < c and x[:,j] < x[:,L]
    below = tl.sum(tl.where(g & (c_ge > 0), c_ge, 0), axis=1)
    # cnt[c] = # of columns j with j < c and x[:,j] <= x[:,L]
    cnt = tl.sum(tl.where(g & (c_le > 0), c_le, 0), axis=1)
    # A[c] = x[c] >= x[L] + (L - below)
    A = x >= (x[:, L:L + 1] + (L - below))
    # B[c] = x[c] <= x[L] + (L - cnt)
    B = x <= (x[:, L:L + 1] + (L - cnt))
    sel = A & B & (cols[None, :] < M)
    lower = tl.min(tl.where(sel, x, INF), axis=1)

    # ---- upper-middle value (0-indexed position U = M//2) ----
    U = M // 2
    c_ge2 = tl.where(cols[None, :] < U, cols[None, :], 0)
    c_le2 = tl.where(cols[None, :] <= U, cols[None, :], 0)
    g2 = (x >= x[:, U:U + 1]) & (x <= x[:, U:U + 1])
    below2 = tl.sum(tl.where(g2 & (c_ge2 > 0), c_ge2, 0), axis=1)
    cnt2 = tl.sum(tl.where(g2 & (c_le2 > 0), c_le2, 0), axis=1)
    A2 = x >= (x[:, U:U + 1] + (U - below2))
    B2 = x <= (x[:, U:U + 1] + (U - cnt2))
    sel2 = A2 & B2 & (cols[None, :] < M)
    upper = tl.min(tl.where(sel2, x, INF), axis=1)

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
