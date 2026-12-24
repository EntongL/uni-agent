import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_fullK_kernel(
    A_ptr, W_ptr, C_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    """C = A @ W^T, full-K contraction with tl.dot (BK >= 16).
    A (M, K) row-major, W (N, K) row-major, C (M, N)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K
    amask = mask_m[:, None] & mask_k[None, :]
    wmask = mask_n[:, None] & mask_k[None, :]

    a = tl.load(A_ptr + offs_m[:, None] * K + offs_k[None, :], mask=amask, other=0.0)   # (BM, BK)
    w = tl.load(W_ptr + offs_n[:, None] * K + offs_k[None, :], mask=wmask, other=0.0)   # (BN, BK)
    b = tl.trans(w)                                                                     # (BK, BN)
    acc = tl.dot(a, b)                                                                  # (BM, BN) f32

    cmask = mask_m[:, None] & mask_n[None, :]
    tl.store(C_ptr + offs_m[:, None] * N + offs_n[None, :], acc, mask=cmask)


@triton.jit
def _mm_smallK_kernel(
    A_ptr, W_ptr, C_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr,
    NPB: tl.constexpr,
):
    """Scalar-GEMM fallback for K < 16 (tl.dot needs inner dim >= 16).
    1D grid over (M/BM) * (N/BN) tiles."""
    pid = tl.program_id(0)
    pid_m = pid // NPB
    pid_n = pid % NPB
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K):
        a = tl.load(A_ptr + offs_m * K + k, mask=mask_m, other=0.0)
        w = tl.load(W_ptr + offs_n * K + k, mask=mask_n, other=0.0)
        acc += a[:, None] * w[None, :]
    cmask = mask_m[:, None] & mask_n[None, :]
    tl.store(C_ptr + offs_m[:, None] * N + offs_n[None, :], acc, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples
        self.input_features = input_features
        self.output_features = output_features

    def forward(self, input_tensor):
        device = input_tensor.device
        A = input_tensor                       # (M, K) contiguous K-major
        W = self.weight                        # (N, K) contiguous K-major
        M, K = A.shape
        N = self.output_features

        # Operator: result = mm(input, weight^T)  ->  (M, N)
        C = torch.empty((M, N), device=device, dtype=A.dtype)
        if K >= 16:
            BM = max(16, min(triton.next_power_of_2(M), 128))
            BN = max(16, min(triton.next_power_of_2(N), 128))
            BK = max(16, triton.next_power_of_2(K))
            _mm_fullK_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
                A, W, C, M, N, K, BM=BM, BN=BN, BK=BK)
        else:
            BM = max(16, min(triton.next_power_of_2(M), 128))
            BN = max(16, min(triton.next_power_of_2(N), 128))
            npb = triton.cdiv(N, BN)
            _mm_smallK_kernel[(triton.cdiv(M, BM) * npb,)](
                A, W, C, M, N, K, BM=BM, BN=BN, NPB=npb)
        return C
