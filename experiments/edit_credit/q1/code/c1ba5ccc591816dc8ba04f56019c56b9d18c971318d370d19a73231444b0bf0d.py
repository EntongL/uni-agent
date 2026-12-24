import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(A, B, C,
                    M, N, K,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    offs_m2 = tl.arange(0, BM)
    offs_n2 = tl.arange(0, BN)

    a_ptrs = A + b * M * K + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + b * K * N + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
        b_mask = (offs_k[:, None] < K) & (offs_n[None, :] < N)
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        bmat = tl.load(b_ptrs, mask=b_mask, other=0.0)
        acc += tl.dot(a, bmat)
        a_ptrs += BK
        b_ptrs += BK * N
        offs_k += BK

    # exp via the exp2 intrinsic so the whole op stays in the Triton/NPU path.
    c = tl.math.exp(acc)
    c_mask = (offs_m2[:, None] < M) & (offs_n2[None, :] < N)
    c_ptrs = C + b * M * N + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, c, mask=c_mask)


def _next_pow2(x):
    p = 1
    while p < x:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, M, K = x1.shape
        _, _, N = x2.shape
        out = torch.empty((B, M, N), dtype=x1.dtype, device=x1.device)

        BM = _next_pow2(M)
        BN = _next_pow2(N)
        BK = _next_pow2(K)
        BM = max(BM, 16)
        BN = max(BN, 16)
        BK = max(BK, 16)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_exp_kernel[grid](x1, x2, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
