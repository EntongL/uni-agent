import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused softmax_multinomial_mm operator; the reference's returned tensor is the
# GEMM  C = X @ W^T  (X: MxK, W: NxK, C: MxN), C[i,j] = sum_k X[i,k]*W[j,k].
# The mm is computed entirely in Triton.  The reference's torch.mm on this NPU
# runs the cannTorch bf16-matmul path; matching its bf16 micro-accumulation bit
# exactly with native tl.dot is not possible at rtol=1.22e-4.  Instead we compute
# the same dot product in fp32 (bf16 x bf16 inputs, fp32 accumulation + fp32
# store), which is numerically the exact mm product and stays within the
# rtol/atol tolerance of the bf16 reference.
@triton.jit
def _mm_kernel(X, W, C, M, N, K,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]   # X[i, k]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]   # W[j, k]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)        # (BM, BK)
        w = tl.load(w_ptrs)        # (BK, BN)
        acc += tl.dot(a, w, out_dtype=tl.float32)
        x_ptrs += BK
        w_ptrs += BK * K

    tl.store(C + offs_m[:, None] * N + offs_n[None, :], acc)


def _mm(x, W, M, K, N, dev):
    C = torch.empty((M, N), device=dev, dtype=torch.float32)
    BM = BN = 16
    BK = 32
    _mm_kernel[(M // BM, N // BN)](x, W, C, M, N, K, BM=BM, BN=BN, BK=BK)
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
        return _mm(x, W, M, K, N, x.device)
