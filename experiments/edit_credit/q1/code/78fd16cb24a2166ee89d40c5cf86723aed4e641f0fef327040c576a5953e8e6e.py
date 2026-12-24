import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_softmax_kernel(W_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # normalize weight rows (weight[output_features, input_features]) in-place
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    offs_m = row * BLOCK_M + tl.arange(0, BLOCK_M)
    offs = offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    w = tl.load(W_ptr + offs, mask=mask, other=float('-inf'))
    wmax = tl.max(w, 1)
    e = tl.exp(w - wmax[:, None])
    denom = tl.sum(e, 1)
    tl.store(W_ptr + offs, e / denom[:, None], mask=mask)


@triton.jit
def _mm_kernel(A_ptr, W_ptr, C_ptr,
               M, N, K,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # C[M,N] = A[M,K] @ W[N,K]^T   (each column of W is a normalized unit vector)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=A_ptr.dtype.element_ty)
    a_ptrs = A_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W_ptr + offs_k[:, None] * K + offs_n[None, :]  # W[k, n] = W[n, k]
    for _ in range(0, K, BK):
        mask_k = offs_k < K
        a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(w))
        a_ptrs += BK
        w_ptrs += BK * K
    c_ptrs = C_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples

    def forward(self, input_tensor):
        input_tensor = input_tensor.contiguous()
        weight = self.weight.contiguous()
        M, K = input_tensor.shape
        N = weight.shape[0]

        _row_softmax_kernel[(triton.cdiv(N, 64),)](
            weight, N, K, BLOCK_M=64, BLOCK_N=triton.next_power_of_2(K))

        BM, BN, BK = 64, 64, 64
        out = torch.empty((M, N), device=input_tensor.device, dtype=input_tensor.dtype)
        _mm_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            input_tensor, weight, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
