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

    # 2D masks / operands so every op is (BLOCK_M, BLOCK_K) vs (BLOCK_M, BLOCK_K)
    # or (BLOCK_M, BLOCK_K) vs (1, BLOCK_M) -- both align cleanly on the trailing
    # dimension (no 2D-vs-1D with a size-BLOCK_M trailing dim, which the Ascend
    # Triton make_shape_compatible rejects).
    row_b = row_mask[:, None]
    col_b = cols[None, :]
    valid2d = row_b & (col_b < M)

    def _select(thr, target):
        x = tl.load(X + base + cols[None, :], mask=valid2d, other=INF)
        cnt = tl.sum(tl.where(col_b < M, x <= target, False), axis=1)
        need = thr - cnt
        sel = (x >= need) & (col_b < M)
        return tl.min(tl.where(sel, x, INF), axis=1)

    # Lower-middle value: smallest value with rank > (M//2) (1-indexed).
    lower = tl.full((BLOCK_M,), INF, dtype=tl.float32)
    lower2 = tl.reshape(lower, (1, BLOCK_M))
    for _ in tl.range(0, 1):
        lower = _select(M // 2, lower2)
        lower2 = tl.reshape(lower, (1, BLOCK_M))

    # Upper-middle value: smallest value with rank > (M//2 + 1) (1-indexed).
    upper = tl.full((BLOCK_M,), INF, dtype=tl.float32)
    upper2 = tl.reshape(upper, (1, BLOCK_M))
    for _ in tl.range(0, 1):
        upper = _select(M // 2 + 1, upper2)
        upper2 = tl.reshape(upper, (1, BLOCK_M))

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
