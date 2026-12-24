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

    # For each row in this tile, compute the running sum of log(x[r, col])
    # over rows 0..r (inclusive), restricted to rows within this tile.
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for r in tl.range(pid_m * BLOCK_M, (pid_m + 1) * BLOCK_M):
        x = tl.load(X_ptr + r * N + offs_n, mask=mask_n, other=1.0)
        lx = tl.log(x)
        # broadcast lx across the row tile; it contributes to every row >= r
        contrib = tl.where(offs_m[:, None] >= r, lx[None, :], 0.0)
        acc += contrib

    # Contribution from all rows strictly before this tile: a constant prefix
    # per column, equal to sum_{r < pid_m*BLOCK_M} log(x[r, col]).
    base = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for r in tl.range(0, pid_m * BLOCK_M):
        x = tl.load(X_ptr + r * N + offs_n, mask=mask_n, other=1.0)
        base += tl.log(x)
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
