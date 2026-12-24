import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(
    A_ptr, B_ptr, C_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    bid = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_base = A_ptr + bid * M * K
    b_base = B_ptr + bid * K * N

    a_ptrs = a_base + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = b_base + offs_k[:, None] * N + offs_n[None, :]

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _kk in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs, mask=(mask_m[:, None] & mask_k[None, :]), other=0.0)
        bmat = tl.load(b_ptrs, mask=(mask_k[:, None] & mask_n[None, :]), other=0.0)
        acc = tl.dot(a, bmat, acc)
        a_ptrs += BK
        b_ptrs += BK * N

    acc = acc * acc

    c_ptrs = C_ptr + bid * M * N + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc, mask=(mask_m[:, None] & mask_n[None, :]))


def _next_pow2(x):
    n = 16
    while n < x:
        n *= 2
    return n


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        c = torch.empty((B, M, N), device=x.device, dtype=x.dtype)

        BM = _next_pow2(M)
        BN = _next_pow2(N)
        BK = _next_pow2(K)
        BM = max(16, BM)
        BN = max(16, BN)
        BK = max(16, BK)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_square_kernel[grid](x, y, c, M, N, K, BM=BM, BN=BN, BK=BK)
        return c
