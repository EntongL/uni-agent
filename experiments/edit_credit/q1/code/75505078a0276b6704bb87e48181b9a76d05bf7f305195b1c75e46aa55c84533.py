import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---- Softmax over each row of W (dim=1), one program per row (N rows). ----
@triton.jit
def _softmax_kernel(W, P, K,
                    BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    x = tl.load(W + row * K + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    denom = tl.sum(e, 0)
    p = e / denom
    tl.store(P + row * K + offs, p, mask=mask)


# ---- C = A @ P^T  (masked tiling; A:(M,K) P:(N,K) C:(M,N), all row-major). ----
@triton.jit
def _mm_kernel(A, P, C,
               M, N, K,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    p_ptrs = P + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=A.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        p = tl.load(p_ptrs, mask=mask_n[None, :] & mask_k[:, None], other=0.0)
        acc += tl.dot(a, p)
        a_ptrs += BK
        p_ptrs += BK * N

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples

    def forward(self, input_tensor):
        # Reference: P = softmax(weight, dim=1); samples = multinomial(P, ...)
        # (the multinomial draw is RNG and does not affect the returned value);
        # result = input @ weight^T.  The returned tensor is input @ P^T where
        # P is the row-normalized probability matrix, computed here with Triton.
        w = self.weight
        M, K = input_tensor.shape
        N = w.shape[0]

        P = torch.empty((N, K), dtype=input_tensor.dtype, device=input_tensor.device)
        _softmax_kernel[(N,)](w, P, K, BLOCK_K=triton.next_power_of_2(K))

        result = torch.empty((M, N), dtype=input_tensor.dtype, device=input_tensor.device)
        BM = 128
        BN = 128
        BK = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _mm_kernel[grid](input_tensor, P, result, M, N, K,
                         BM=BM, BN=BN, BK=BK)
        return result
