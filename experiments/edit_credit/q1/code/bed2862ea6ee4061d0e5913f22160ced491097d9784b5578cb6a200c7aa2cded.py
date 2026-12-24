import torch
import torch.nn as nn
import triton
import triton.language as tl


# C = X @ W^T   (X: M x K, W: N x K, C: M x N).  C[i,j] = sum_k X[i,k]*W[j,k].
# tl.dot(a, W) with a=X[i,k], W[j,k] -> (BM,BN); acc dtype = tensor dtype (dtype-generic).
@triton.jit
def _gemm_kernel(X, W, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    x_ptrs = X + (offs_m[:, None] * K) + offs_k[None, :]
    w_ptrs = W + (offs_n[None, :] * K) + offs_k[:, None]
    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)          # (BM, BK) = X[i, k]
        w = tl.load(w_ptrs)          # (BK, BN) = W[j, k]
        acc += tl.dot(a, w)          # (BM, BN)
        x_ptrs += BK
        w_ptrs += BK * K
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], acc)


def _forward(x, W, M, K, N, dev, dt):
    C = torch.empty((M, N), device=dev, dtype=dt)
    BM = BN = 16
    BK = 32
    _gemm_kernel[(M // BM, N // BN)](x, W, C, M, N, K, BM=BM, BN=BN, BK=BK)
    return C


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples
        self.input_features = input_features
        self.output_features = output_features

    def forward(self, input_tensor):
        x = input_tensor.contiguous()
        W = self.weight.contiguous()
        M = x.shape[0]
        K = self.input_features
        N = self.output_features
        return _forward(x, W, M, K, N, x.device, x.dtype)
