import torch
import torch.nn as nn
import triton
import triton.language as tl


# GEMM: C = X @ W^T   (X: M x K fp32, W: N x K fp32)
# fp32 accumulate over the K reduction in a single tl.dot call (BK=K) so the
# per-element value is exactly X[i,k]*W[j,k] summed once in fp32.
@triton.jit
def _mm_dot(X, W, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, K)
    a = tl.load(X + offs_m[:, None] * K + offs_k[None, :])
    b = tl.load(W + offs_n[None, :] * K + offs_k[:, None])
    c = tl.dot(a, b)
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], c)


# GEMM: C = X @ W^T via explicit fp32 outer-product accumulation, K ascending.
@triton.jit
def _mm_mul(X, W, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=torch.float32)
    a_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        w = tl.load(w_ptrs)
        acc += a * w
        a_ptrs += BK
        w_ptrs += BK * K
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], acc)


def _forward(x, W, dtype, M, K, N, device):
    C = torch.empty((M, N), device=device, dtype=dtype)
    BM = BN = 16
    _mm_dot[(M // BM, N // BN)](x, W, C, M, N, K, BM=BM, BN=BN)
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
        return _forward(x, W, x.dtype, M, K, N, x.device)
