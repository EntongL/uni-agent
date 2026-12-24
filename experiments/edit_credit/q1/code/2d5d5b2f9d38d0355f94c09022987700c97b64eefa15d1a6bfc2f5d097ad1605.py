import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_transb_kernel(X, W, C,
                        M, K, N,
                        BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    # Computes C[m, n] = sum_k X[m, k] * W[n, k]  (i.e. X @ W^T)
    # directly, by reading the W^T tile straight out of the stored W buffer.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    # W stored row-major [N, K]; element W[n, k] -> W^T[k, n]
    b_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _k in range(0, K // BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        b_ptrs += BK
    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples

    def forward(self, input_tensor):
        x = input_tensor
        M, K = x.shape
        N = self.weight.shape[0]
        C = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM, BN, BK = 64, 32, 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemm_transb_kernel[grid](x, self.weight, C, M, K, N,
                                  BM=BM, BK=BK, BN=BN)
        return C
