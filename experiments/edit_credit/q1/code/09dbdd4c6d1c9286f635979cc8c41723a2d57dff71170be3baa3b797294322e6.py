import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_kernel(A, B, C,
                 M, N, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + (offs_m[:, None] * K) + offs_k[None, :]
    b_ptrs = B + (offs_n[None, :] * K) + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=A.dtype.element_ty)
    for _k in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK * K

    c_ptrs = C + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(c_ptrs, acc)


def _launch_gemm(A, B, C, M, N, K):
    BM = 16
    BN = 16
    BK = 16
    grid = (M // BM, N // BN)
    _gemm_kernel[grid](A, B, C, M, N, K, BM=BM, BN=BN, BK=BK)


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
        C = torch.empty((M, N), device=x.device, dtype=x.dtype)
        _launch_gemm(x, W, C, M, N, K)
        return C
