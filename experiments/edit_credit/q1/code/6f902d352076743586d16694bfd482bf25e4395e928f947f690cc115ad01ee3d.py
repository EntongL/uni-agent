import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _col_softmax_kernel(W_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # Per-column softmax over W[N, K]: each column k holds W[0..N-1, k]; the
    # column becomes a normalized probability vector.  W is contiguous [N, K].
    pid_c = tl.program_id(0)          # column k
    offs_k = pid_c * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_r = tl.arange(0, BLOCK_M)
    for kb in range(0, K, BLOCK_N):
        kk = pid_c * BLOCK_N + kb + tl.arange(0, BLOCK_N)
        cmask = (offs_r[:, None] < M) & (kk[None, :] < N)
        base = offs_r[:, None] * K + kk[None, :]
        col = tl.load(W_ptr + base, mask=cmask, other=float('-inf'))
        cmax = tl.max(col, 0)
        e = tl.exp(col - cmax)
        csum = tl.sum(e, 0)
        tl.store(W_ptr + base, e / csum, mask=cmask)


@triton.jit
def _mm_at_kernel(A_ptr, W_ptr, C_ptr,
                  M, N, K,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # C[M, N] = A[M, K] @ W[N, K]^T   i.e. C[m, n] = sum_k A[m, k] * W[n, k]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=A_ptr.dtype.element_ty)
    a_ptrs = A_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W_ptr + offs_n[None, :] * K + offs_k[:, None]  # w[k, n] = W[n, k]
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

        _col_softmax_kernel[(triton.cdiv(K, 64),)](
            weight, N, K, BLOCK_M=128, BLOCK_N=64)

        out = torch.empty((M, N), device=input_tensor.device, dtype=input_tensor.dtype)
        BM, BN, BK = 64, 64, 64
        _mm_at_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            input_tensor, weight, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
