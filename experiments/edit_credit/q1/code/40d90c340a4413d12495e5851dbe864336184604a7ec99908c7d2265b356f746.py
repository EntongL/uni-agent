import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(X_ptr, Y_ptr, N, M,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    cmask = mask_m[:, None] & mask_n[None, :]

    # --- in-block exclusive cumsum over rows (axis 0) -----------------------
    # For each row tile, compute log(x) then a 2D cumulative sum over the row
    # axis; this gives, for row m, the sum of log(x[r, col]) for r in
    # [pid_m*BLOCK_M, m] restricted to this tile (rows before the tile are
    # excluded by the in_block mask).
    xm = tl.load(X_ptr + offs_m[:, None] * N + offs_n[None, :],
                 mask=cmask, other=1.0)
    lx = tl.log(xm)
    in_block = (offs_m >= pid_m * BLOCK_M) & (offs_m < (pid_m + 1) * BLOCK_M)
    lx = tl.where(in_block[:, None], lx, 0.0)
    acc = tl.cumsum(lx, axis=0)

    # --- constant prefix from all rows strictly before this tile ------------
    # base[col] = sum_{r < pid_m*BLOCK_M} log(x[r, col]). Compute it with one
    # vectorized cumsum over a [BLOCK_M, BLOCK_N] tile of earlier rows: the
    # value at the last valid row of that tile is the full prefix.
    prev_m = pid_m * BLOCK_M - 1
    if prev_m >= 0:
        offs_pm = prev_m - BLOCK_M + 1 + tl.arange(0, BLOCK_M)
        pmask = (offs_pm >= 0) & (offs_pm < M)
        pmask = pmask[:, None] & mask_n[None, :]
        px = tl.load(X_ptr + offs_pm[:, None] * N + offs_n[None, :],
                     mask=pmask, other=1.0)
        plx = tl.log(px)
        plx = tl.where((offs_pm >= 0)[:, None], plx, 0.0)
        pacc = tl.cumsum(plx, axis=0)
        base = tl.max(tl.where(offs_pm[:, None] == prev_m, pacc, 0.0), axis=0)
        acc += base[None, :]

    tl.store(Y_ptr + offs_m[:, None] * N + offs_n[None, :], acc, mask=cmask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_N = min(128, triton.next_power_of_2(max(N, 1)))
        BLOCK_M = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _log_cumsum_kernel[grid](x, y, N, M, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return y
