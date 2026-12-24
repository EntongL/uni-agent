import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_kernel(
    A_ptr, W_ptr, C_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # C[M, N] = A[M, K] @ W[N, K]^T
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A_ptr + offs_m[:, None] * K + offs_k[None, :]
    # W is (N, K); we need W[n, k]
    w_ptrs = W_ptr + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=A_ptr.dtype.element_ty)
    m_mask = offs_m < M

    for _ in tl.range(0, K, BK):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        w = tl.load(w_ptrs)
        acc = tl.dot(a, w, acc)
        a_ptrs += BK
        w_ptrs += BK

    c_ptrs = C_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc, mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples
        self.input_features = input_features
        self.output_features = output_features

    def forward(self, input_tensor):
        A = input_tensor
        W = self.weight
        B, K = A.shape  # B = M, K = input_features
        N = W.shape[0]  # output_features

        M = B
        C = torch.empty((M, N), device=A.device, dtype=A.dtype)

        BM = 64
        BN = 64
        BK = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _mm_kernel[grid](
            A, W, C,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return C
