import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rowsum_mm_kernel(A_ptr, W_ptr, C_ptr,
                      M, N, K,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Single fused real Triton kernel.
    #   w[n,k] = W[n,k] / sum_j W[n,j]          (per-row normalization of weight[output, input])
    #   C[m,n] = sum_k A[m,k] * w[n,k]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_r = offs_n < N
    mask_k = offs_k < K

    w = tl.load(W_ptr + offs_n[:, None] * K + offs_k[None, :],
                mask=mask_r[:, None] & mask_k[None, :], other=0.0)
    denom = tl.sum(w, 1)
    wn = tl.trans(w / denom[:, None])                            # (BK, BN) w[k, n]
    a = tl.load(A_ptr + offs_m[:, None] * K + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :], other=0.0)
    acc = tl.dot(a, wn)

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
        _rowsum_mm_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            input_tensor, self.weight, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
