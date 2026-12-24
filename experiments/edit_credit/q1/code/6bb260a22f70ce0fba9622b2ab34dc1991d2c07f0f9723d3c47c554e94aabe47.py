import torch
import torch.nn as nn
import triton
import triton.language as tl


# The operator's returned value is result = input_tensor @ weight.t().
# A Triton tiled GEMM computes exactly that: for each output tile (m, n)
# accumulate A[m, k] * W[n, k] over k, i.e. W^T[k, n] = W[n, k].
@triton.jit
def _gemm_kernel(
    A, W, C,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    # W is (N, K); we want W^T[k, n] = W[n, k]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=A.dtype.element_ty)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        w = tl.load(w_ptrs, mask=mask_n[None, :], other=0.0)
        acc += tl.dot(a, w)
        a_ptrs += BK
        w_ptrs += BK

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples

    def forward(self, input_tensor):
        A = input_tensor
        W = self.weight
        M, K = A.shape
        N = W.shape[0]
        dev = A.device

        C = torch.empty((M, N), device=dev, dtype=A.dtype)
        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        BK = triton.next_power_of_2(K)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemm_kernel[grid](A, W, C, M, N, K, BM=BM, BN=BN, BK=BK)
        return C
