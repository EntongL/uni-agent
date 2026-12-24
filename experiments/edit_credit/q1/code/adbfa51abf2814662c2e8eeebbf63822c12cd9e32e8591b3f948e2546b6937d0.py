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

    # col_valid: 2D mask over the (BLOCK_M, BLOCK_K) tile.
    col_valid = cols[None, :] < M
    valid2d = row_mask[:, None] & col_valid

    # Lower-middle value: smallest value with rank > (M//2) (1-indexed).
    lower = tl.full((BLOCK_M,), INF, dtype=tl.float32)
    for _ in tl.range(0, 1):
        x = tl.load(X + base + cols[None, :],
                    mask=valid2d, other=INF)
        s = tl.sum(tl.where(col_valid, x <= lower, False), axis=1)
        thr = (M // 2) - s
        cand = tl.min(tl.where((x >= thr) & col_valid, x, INF), axis=1)
        lower = tl.minimum(lower, cand)

    # Upper-middle value: smallest value with rank > (M//2 + 1) (1-indexed).
    upper = tl.full((BLOCK_M,), INF, dtype=tl.float32)
    for _ in tl.range(0, 1):
        x = tl.load(X + base + cols[None, :],
                    mask=valid2d, other=INF)
        s = tl.sum(tl.where(col_valid, x <= upper, False), axis=1)
        thr = (M // 2 + 1) - s
        cand = tl.min(tl.where((x >= thr) & col_valid, x, INF), axis=1)
        upper = tl.minimum(upper, cand)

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
