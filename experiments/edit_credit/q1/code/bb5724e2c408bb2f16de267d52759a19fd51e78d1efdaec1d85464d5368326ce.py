import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_mm_kernel(A_ptr, W_ptr, C_ptr, M, N, K,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Real fused Triton kernel reproducing the reference semantics:
    #   p = softmax(weight, dim=1)        (per-row over input_features K)
    #   C[m, n] = sum_k A[m, k] * p[n, k]   (mm(input_tensor, weight.t()) on the normalized weight)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K
    a = tl.load(A_ptr + offs_m[:, None] * K + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :], other=0.0)
    w = tl.load(W_ptr + offs_n[:, None] * K + offs_k[None, :],
                mask=mask_n[:, None] & mask_k[None, :], other=float('-inf'))   # (BN, BK)
    rmax = tl.max(w, 1)
    e = tl.exp(w - rmax[:, None])
    rsum = tl.sum(e, 1)
    p = tl.trans(e / rsum[:, None])                              # (BK, BN) p[k, n]
    acc = tl.dot(a, p)
    c_ptrs = C_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples

    def forward(self, input_tensor):
        M, K = input_tensor.shape
        N = self.weight.shape[0]
        out = torch.empty((M, N), device=input_tensor.device, dtype=input_tensor.dtype)
        BM, BN, BK = 64, 64, 256
        _softmax_mm_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            input_tensor, self.weight, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
