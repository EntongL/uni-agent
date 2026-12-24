import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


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
        a_mask = mask_m[:, None]
        w_mask = mask_n[None, :]
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        w = tl.load(w_ptrs, mask=w_mask, other=0.0)
        acc += tl.dot(a, w)
        a_ptrs += BK
        w_ptrs += BK

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    c_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(c_ptrs, acc, mask=c_mask)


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

        probabilities = torch.softmax(W, dim=1)
        samples = torch.multinomial(probabilities, self.num_samples, replacement=True)

        out_dtype = A.dtype
        A2 = A.contiguous()
        W2 = W.contiguous()

        C = torch.empty((M, N), device=A.device, dtype=out_dtype)

        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = min(triton.next_power_of_2(K), 32)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemm_kernel[grid](A2, W2, C, M, N, K, BM=BM, BN=BN, BK=BK)
        return C
