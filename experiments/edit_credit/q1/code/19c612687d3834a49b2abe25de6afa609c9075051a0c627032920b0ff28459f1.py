import torch
import triton
import triton.language as tl


@triton.jit
def _min_broadcast_kernel(x_ptr, out_ptr,
                          M, N,
                          BLOCK_M: tl.constexpr,
                          BLOCK_N: tl.constexpr):
    # grid: (num_m, num_n). Each program reduces over N (dim=1) for a BLOCK_M
    # slice of rows, then writes the per-row minimum broadcast across its BLOCK_N
    # columns.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # Load the full row tile (BLOCK_M x BLOCK_N) covering all N columns for these
    # rows. N must be a multiple of BLOCK_N so every column is covered exactly once.
    base = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tile = tl.load(base, mask=mask, other=float('inf'))

    # Minimum along dim=1 (the N axis).
    row_min = tl.min(tile, axis=1)  # shape (BLOCK_M,)

    # Broadcast the per-row minimum across the N columns and store.
    out_base = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_base, row_min[:, None], mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        if self.dim == 0:
            # Treat axis 0 as the reduced (inner) axis by transposing the view.
            a = x.t()  # shape (N, M); reduce along axis 0
            N, M = a.shape
            out_t = torch.empty_like(a)
            BLOCK_N = min(256, triton.next_power_of_2(N))
            BLOCK_M = min(256, triton.next_power_of_2(M))
            grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
            _min_broadcast_kernel[grid](a, out_t, M, N,
                                        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
            return out_t.t().contiguous()

        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = min(256, triton.next_power_of_2(N))
        BLOCK_M = min(256, triton.next_power_of_2(M))
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _min_broadcast_kernel[grid](x, out, M, N,
                                    BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
