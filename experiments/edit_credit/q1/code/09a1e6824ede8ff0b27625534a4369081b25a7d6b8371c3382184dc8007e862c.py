import torch
import triton
import triton.language as tl


@triton.jit
def _unsqueeze_multiply_kernel(x_ptr, y_ptr, out_ptr, M, N, scaling_factor, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    num_n_blocks = N // BLOCK_N
    pid_m = pid // num_n_blocks
    pid_n = pid % num_n_blocks

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    x_vals = tl.load(x_ptr + offs_m * N + offs_n)
    y_vals = tl.load(y_ptr + offs_m * N + offs_n)
    result = x_vals * y_vals * scaling_factor
    # output shape is [M, 1, N], so element (m, 0, n) is at m*N + n
    tl.store(out_ptr + offs_m * N + offs_n, result)


class ModelNew(torch.nn.Module):
    def forward(self, x, y, dim, scaling_factor):
        M, N = x.shape
        out = torch.empty(M, 1, N, dtype=x.dtype, device=x.device)
        BLOCK_M = 16
        BLOCK_N = 32
        grid = ((M + BLOCK_M - 1) // BLOCK_M, 1)
        _unsqueeze_multiply_kernel[grid](x, y, out, M, N, scaling_factor, BLOCK_M, BLOCK_N)
        return out
