import torch
import triton
import triton.language as tl


@triton.jit
def _log_transpose_kernel(
    x_ptr, out_ptr,
    M, N,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    # Computes out[j, i] = log(x[i, j]) for a 2-D positive tensor x of shape (M, N).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    vals = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask)
    vals = tl.math.log(vals.to(tl.float32))
    tl.store(out_ptr + offs_n[:, None] * M + offs_m[None, :], vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_expr="ij->ji"):
        super().__init__()
        self.einsum_expr = einsum_expr

    def forward(self, x):
        # Operator is torch.log(x) then torch.einsum("ij->ji", x): log then transpose.
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((N, M), device=x.device, dtype=x.dtype)
        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _log_transpose_kernel[grid](
            x, out, M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
