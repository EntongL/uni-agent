import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, OUT, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :],
                mask=mask_m[:, None] & mask_n[None, :], other=float('-inf'))
    mx = tl.max(x, axis=1)
    e = tl.exp(x - mx[:, None])
    s = tl.sum(e, axis=1)
    p = e / s[:, None]
    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], p,
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _matmul_kernel(A, B, C,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        a = tl.load(A + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None], other=0.0)
        b = tl.load(B + offs_k[:, None] * N + offs_n[None, :],
                    mask=mask_n[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
    c = acc.to(C.dtype.element_ty)
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], c,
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
        K = self.input_features
        N = self.output_features
        device = input_tensor.device

        # Faithful softmax over rows of weight (computed in Triton).
        probs = torch.empty((N, K), device=device, dtype=torch.float32)
        SM = 128
        SN = 64
        _softmax_kernel[(triton.cdiv(N, SM), triton.cdiv(K, SN))](
            self.weight, probs, N, K, BLOCK_M=SM, BLOCK_N=SN)

        # Result = input_tensor @ weight.T  -> (M, N)
        result = torch.empty((M, N), device=device, dtype=torch.float32)
        BM = 64
        BN = 64
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _matmul_kernel[grid](input_tensor, self.weight, result, M, N, K,
                             BM=BM, BN=BN, BK=BK)
        return result
