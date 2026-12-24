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

    x_base = x_ptr + pid_b * M * K
    y_base = y_ptr + pid_b * K * N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for _ in range(0, K, BLOCK_K):
        mask_k = offs_k < K
        a = tl.load(x_base + offs_m[:, None] * K + offs_k[None, :],
                    mask=(mask_m[:, None] & mask_k[None, :]), other=0.0)
        b = tl.load(y_base + offs_k[:, None] * N + offs_n[None, :],
                    mask=(mask_k[:, None] & mask_n[None, :]), other=0.0)
        acc = tl.dot(a, b, acc)

    acc = acc * acc

    out_base = out_ptr + pid_b * M * N
    tl.store(out_base + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=(mask_m[:, None] & mask_n[None, :]))


def _next_pow2(v):
    n = max(1, int(v))
    p = 1
    while p < n:
        p <<= 1
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        B, M, K = x.shape
        N = y.shape[2]
        out = torch.empty((B, M, N), device=x.device, dtype=x.dtype)

        BM = _next_pow2(M)
        BN = _next_pow2(N)
        BK = _next_pow2(K)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_square_kernel[grid](
            x, y, out,
            B, M, K, N,
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
        )
        return out
