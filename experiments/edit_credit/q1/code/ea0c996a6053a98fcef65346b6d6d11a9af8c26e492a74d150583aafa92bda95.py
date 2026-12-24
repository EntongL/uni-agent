import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(
    x_ptr, y_ptr, c_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K

    # x: [B, M, K], y: [B, K, N]
    x_ptrs = x_ptr + b * M * K + offs_m[:, None] * K + offs_k[None, :]
    y_ptrs = y_ptr + b * K * N + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, K, BK):
        a = tl.load(x_ptrs, mask=(mask_m[:, None] & mask_k[None, :]), other=0.0)
        bmat = tl.load(y_ptrs, mask=(mask_k[:, None] & mask_n[None, :]), other=0.0)
        acc = tl.dot(a, bmat, acc)
        x_ptrs += BK
        y_ptrs += BK * N

    c = acc * acc

    offs_c_m = offs_m
    offs_c_n = offs_n
    c_ptrs = c_ptr + b * M * N + offs_c_m[:, None] * N + offs_c_n[None, :]
    tl.store(c_ptrs, c.to(c_ptr.dtype.element_ty), mask=(mask_m[:, None] & mask_n[None, :]))


def _next_pow2(v):
    v = max(1, int(v))
    n = 1
    while n < v:
        n <<= 1
    return n


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        B, M, K = x.shape
        _, K2, N = y.shape
        c = torch.empty((B, M, N), dtype=x.dtype, device=x.device)

        BM = min(_next_pow2(M), 64)
        BN = min(_next_pow2(N), 64)
        BK = min(_next_pow2(K), 64)

        grid = (B, triton.cdiv(M, BM), triton.cdiv(N, BN))
        _bmm_square_kernel[grid](x, y, c, M, N, K, BM=BM, BN=BN, BK=BK)
        return c
