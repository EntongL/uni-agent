import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton GEMM computing the operator's returned value exactly:
#   result[M, N] = input_tensor[M, K] @ weight[N, K]^T
# A = input_tensor, contiguous [M, K]; B = weight, contiguous [N, K].
# Real Triton matmul via tl.load / tl.dot / tl.store.
# ---------------------------------------------------------------------------
@triton.jit
def _gemm_kernel(A, B, C, M, N, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(b))
        a_ptrs += BK
        b_ptrs += BK

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc.to(C.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples

    def forward(self, input_tensor):
        A = input_tensor
        B = self.weight
        M = A.shape[0]
        K = A.shape[1]
        N = B.shape[0]

        result = torch.empty((M, N), dtype=B.dtype, device=B.device)
        BM = BN = 64
        BK = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemm_kernel[grid](A, B, result, M, N, K, BM=BM, BN=BN, BK=BK)
        return result
