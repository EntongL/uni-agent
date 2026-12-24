import torch
import triton
import triton.language as tl


@triton.jit
def _mm_neg_kernel(x_ptr, w_ptr, out_ptr,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_k[:, None] * N + offs_n[None, :]

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(w_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        w_ptrs += BK * N

    # fused negation
    acc = -acc

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


def _ceil_pow2(n):
    p = 16
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.weight = torch.nn.Parameter(torch.randn(input_size, hidden_size))

    def forward(self, x):
        M, K = x.shape
        N = self.hidden_size
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = _ceil_pow2(M)
        BN = _ceil_pow2(N)
        BK = _ceil_pow2(K)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _mm_neg_kernel[grid](x, self.weight, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
