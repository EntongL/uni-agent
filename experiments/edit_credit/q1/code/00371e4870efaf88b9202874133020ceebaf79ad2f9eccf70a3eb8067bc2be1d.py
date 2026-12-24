import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_div_kernel(
    X1, X2, OUT,
    B, M, K, N,
    scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x1_ptrs = X1 + b * (M * K) + offs_m[:, None] * K + offs_k[None, :]
    x2_ptrs = X2 + b * (K * N) + offs_k[:, None] * N + offs_n[None, :]

    mask_m = offs_m[:, None] < M
    mask_n = offs_n[None, :] < N
    mask_k = offs_k[:, None] < K

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(x1_ptrs, mask=mask_m & (offs_k[None, :] < K), other=0.0)
        bmat = tl.load(x2_ptrs, mask=(offs_k[:, None] < K) & mask_n, other=0.0)
        acc = tl.dot(a, bmat, acc)
        x1_ptrs += BLOCK_K
        x2_ptrs += BLOCK_K * N

    acc = acc * scale

    out_ptrs = OUT + b * (M * N) + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m & mask_n)


def _next_pow2(x):
    return max(16, triton.next_power_of_2(x))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        B, M, K = x1.shape
        N = x2.shape[2]
        out = torch.empty((B, M, N), device=x1.device, dtype=x1.dtype)

        BLOCK_M = _next_pow2(M)
        BLOCK_N = _next_pow2(N)
        BLOCK_K = _next_pow2(K)

        grid = (B, triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _bmm_div_kernel[grid](
            x1, x2, out,
            B, M, K, N,
            0.5,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out
