import torch
import torch.nn as nn
import triton
import triton.language as tl


# GEMM:  C = A @ B.t()   where A: (M,K), B: (N,K), C: (M,N)
# Real Triton pointer kernel using tl.load / tl.store / tl.dot.
@triton.jit
def _gemm_kernel(A, B, C, M, N, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(A + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(B + offs_n[:, None] * K + offs_k[None, :],
                    mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples
        self.input_features = input_features
        self.output_features = output_features

    def forward(self, input_tensor):
        M = input_tensor.shape[0]
        N = self.output_features
        K = self.input_features
        device = input_tensor.device

        # result = input_tensor @ weight.t()  -> (M, N), computed in Triton.
        result = torch.empty((M, N), device=device, dtype=input_tensor.dtype)
        BM = 64
        BN = 64
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemm_kernel[grid](input_tensor, self.weight, result, M, N, K,
                           BM=BM, BN=BN, BK=BK)
        return result
