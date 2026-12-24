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
    colok = cols[None, :] < M

    # Load each row as a full (BLOCK_M, BLOCK_K) tile.  BLOCK_K >= M so no load
    # mask is needed; zero-pad the column axis (masked lanes -> -inf) with a 2D
    # mask so every op stays same-shape (BLOCK_M, BLOCK_K).
    x = tl.load(X + base + cols[None, :])
    x = tl.where(colok, x, NEG_INF)

    # Sort each row ascending.  Padded -inf land at the front, so the true
    # elements occupy positions [BLOCK_K - M, BLOCK_K).
    s = tl.sort(x, axis=1)

    # The two middle elements of the M true values.
    r0 = M // 2 - 1          # 0-indexed lower-middle within true values
    r1 = M // 2              # 0-indexed upper-middle within true values
    p0 = BLOCK_K - M + r0
    p1 = BLOCK_K - M + r1
    c0 = tl.full((BLOCK_K,), p0, tl.int32)
    c1 = tl.full((BLOCK_K,), p1, tl.int32)
    lower = tl.sum(tl.where(cols[None, :] == c0[None, :], s, NEG_INF), axis=1)
    upper = tl.sum(tl.where(cols[None, :] == c1[None, :], s, NEG_INF), axis=1)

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
