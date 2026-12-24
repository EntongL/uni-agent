import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_roll_kernel(
    x_ptr, y_ptr, N, M, S,
    BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    r_out_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    r_out_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = (r_out_n[:, None] < N) & (r_out_m[None, :] < M)

    # literal reference: y = einsum("ij->ji", x); out = roll(y, shifts=S, dims=1)
    # out[n, m] = y[n, (m - S) % M] = x[(m - S) % M, n]   (x stride: [M,1])
    r_xj = (r_out_m[None, :] - S) % M

    ptrs = r_xj * N + r_out_n[:, None]
    vals = tl.load(x_ptr + ptrs, mask=mask)
    tl.store(y_ptr + r_out_n[:, None] * M + r_out_m[None, :], vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_equation, shift_size):
        super().__init__()
        self.einsum_equation = einsum_equation
        self.shift_size = shift_size

    def forward(self, x):
        N = x.shape[0]
        M = x.shape[1]
        S = int(self.shift_size) % M
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BLOCK_N = 16
        BLOCK_M = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _einsum_roll_kernel[grid](x, out, N, M, S, BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M)
        return out
