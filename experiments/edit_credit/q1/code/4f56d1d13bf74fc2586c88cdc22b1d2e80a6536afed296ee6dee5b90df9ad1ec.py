import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_tril_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    diag,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    x_ptrs = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    x = tl.load(x_ptrs, mask=mask, other=0)

    # logical_not on the loaded (bool) value
    val = (x == 0)

    # tril with diagonal: keep where (row - col) <= diag
    keep = (offs_m[:, None] - offs_n[None, :]) <= diag
    val = val & keep

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _logical_not_tril_kernel[grid](
            x,
            out,
            M,
            N,
            self.input_dim,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )
        return out
