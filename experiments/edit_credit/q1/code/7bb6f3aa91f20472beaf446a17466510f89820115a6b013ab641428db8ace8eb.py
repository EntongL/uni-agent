import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_ge_kernel(X, Y, OUT,
                        M, N,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # X has length M (rows), Y has length N (cols).
    # OUT[i, j] = X[i] >= Y[j]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = rm < M
    mask_n = rn < N

    x_row = tl.load(X + rm, mask=mask_m, other=0.0)          # [BLOCK_M]
    y_col = tl.load(Y + rn, mask=mask_n, other=0.0)          # [BLOCK_N]

    xv = x_row[:, None]
    yv = y_col[None, :]
    ge = xv >= yv                                             # [BLOCK_M, BLOCK_N] bool

    off = rm[:, None] * N + rn[None, :]
    tl.store(OUT + off, ge, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, meshgrid_dim):
        super().__init__()
        self.input_dim = input_dim
        self.meshgrid_dim = meshgrid_dim

    def forward(self, x, y):
        M = self.input_dim
        N = self.meshgrid_dim
        out = torch.empty((M, N), device=x.device, dtype=torch.bool)

        BLOCK_M = max(16, triton.next_power_of_2(M))
        BLOCK_N = max(16, triton.next_power_of_2(N))
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _meshgrid_ge_kernel[grid](x, y, out, M, N,
                                  BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
