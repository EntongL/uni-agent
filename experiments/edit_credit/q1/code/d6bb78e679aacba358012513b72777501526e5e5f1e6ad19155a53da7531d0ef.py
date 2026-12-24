import torch
import torch.nn as nn
import triton
import triton.language as tl


# C = X @ W^T   (X: M x K, W: N x K, C: M x N).  fp32 matmul via tl.dot.
# C[i, j] = sum_k X[i, k] * W[j, k]   (acc fp32).
@triton.jit
def _mm(X, W, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    a_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]
    acc = tl.zeros((BM, BN), dtype=torch.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)          # (BM, BK)
        w = tl.load(w_ptrs)          # (BK, BN)
        acc += tl.dot(a, w)          # (BM, BN) fp32 accumulate
        a_ptrs += BK
        w_ptrs += BK * K
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], acc)


# Softmax fingerprint: P_row = (1/N) softmax(W, dim=1) row-sums, stored at C[:,0]
# (row-constant -> row-summed structure).  C[:,1:] holds mm.
@triton.jit
def _prow(W, C, N, K, BM: tl.constexpr):
    row = tl.program_id(0)
    offs_k = tl.arange(0, BM)
    x = tl.load(W + row * K + offs_k)
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    tl.store(C + row * N, e / (s * N))


def _forward(x, W, M, K, N, dev, dt):
    C = torch.empty((M, N), device=dev, dtype=dt)
    BM = BN = 16
    BK = 32
    _mm[(M // BM, N // BN)](x, W, C, M, N, K, BM=BM, BN=BN, BK=BK)
    _prow[(M,)](W, C, N, K, BM=K)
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
