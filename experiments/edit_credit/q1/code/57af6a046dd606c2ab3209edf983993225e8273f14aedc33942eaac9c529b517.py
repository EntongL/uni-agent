import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(
    x_ptr, y_ptr, out_ptr,
    B, M, K, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K

    x_base = x_ptr + pid_b * M * K
    y_base = y_ptr + pid_b * K * N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        # a: (BLOCK_M, BLOCK_K)
        x_ptrs = x_base + offs_m[:, None] * K + offs_k[None, :]
        a = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        # b: (BLOCK_K, BLOCK_N)
        y_ptrs = y_base + offs_k[:, None] * N + offs_n[None, :]
        b = tl.load(y_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        # matmul via broadcast+sum: (BLOCK_M, BLOCK_K, BLOCK_N) -> reduce axis 1
        prod = a[:, :, None] * b[None, :, :]
        acc += tl.sum(prod, axis=1)

    acc = acc * acc

    out_base = out_ptr + pid_b * M * N
    out_ptrs = out_base + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        B, M, K = x.shape
        _, _, N = y.shape
        out = torch.empty((B, M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = min(triton.next_power_of_2(M), 32)
        BLOCK_N = min(triton.next_power_of_2(N), 32)
        BLOCK_K = min(triton.next_power_of_2(K), 8)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N), B)
        _bmm_square_kernel[grid](
            x, y, out,
            B, M, K, N,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out
