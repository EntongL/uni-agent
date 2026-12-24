import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(
    x_ptr, y_ptr, out_ptr,
    B, M, K, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    K_CONST: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_base = x_ptr + pid_b * M * K
    y_base = y_ptr + pid_b * K * N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for k in tl.range(0, K_CONST):
        # load column k of x: shape (BLOCK_M,)
        a = tl.load(x_base + offs_m * K + k, mask=mask_m, other=0.0)
        # load row k of y: shape (BLOCK_N,)
        b = tl.load(y_base + k * N + offs_n, mask=mask_n, other=0.0)
        acc += a[:, None] * b[None, :]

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

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N), B)
        _bmm_square_kernel[grid](
            x, y, out,
            B, M, K, N,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            K_CONST=K,
        )
        return out
