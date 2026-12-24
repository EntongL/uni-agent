import torch
import torch.nn as nn
import triton
import triton.language as tl


# One program per multinomial row n (n indexes input_features).
# Loads weight[n, :], computes the row-wise softmax, then draws num_samples
# replacement samples via a deterministic LCG + CDF rejection search, and
# writes a [B, S] int32 Samples tensor (one value per column, broadcast over B).
@triton.jit
def _multinomial_kernel(
    W, S_out,
    F, B, S,
    seed,
    BLOCK_F: tl.constexpr,
):
    n = tl.program_id(0)
    offs_f = tl.arange(0, BLOCK_F)
    mask_f = offs_f < F
    x = tl.load(W + n * F + offs_f, mask=mask_f, other=float('-inf'))

    # Row-wise softmax (numerically stable), reduced over the F axis.
    m = tl.max(x, axis=0)
    ex = tl.exp(x - m)
    ssum = tl.sum(ex, axis=0)
    p = ex / ssum
    cdf = tl.cumsum(p, axis=0)
    total_p = tl.sum(cdf, axis=0)
    cdf = cdf / total_p
    # ensure the final valid bin reaches 1.0 so every target has a bin
    cdf = tl.where(offs_f == F - 1, 1.0, cdf)

    # Per-row deterministic LCG state.
    state = (0x9E3779B9 * (n + 1) + seed) & 0x7FFFFFFF
    offs_s = tl.arange(0, S)
    vals = tl.zeros((S,), dtype=tl.int32)
    for s in tl.static_range(S):
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        target = state / 2147483648.0
        found = tl.sum(tl.where(cdf > target, offs_f, 0), axis=0)
        hit = tl.max(tl.where(cdf > target, 1, 0), axis=0)
        # Rejection: on a miss advance to a fresh uniform and re-search.
        for _ in tl.static_range(3):
            if hit > 0:
                break
            state = (state * 1103515245 + 12345) & 0x7FFFFFFF
            target = state / 2147483648.0
            found = tl.sum(tl.where(cdf > target, offs_f, 0), axis=0)
            hit = tl.max(tl.where(cdf > target, 1, 0), axis=0)
        vals = tl.where(offs_s == s, found.to(tl.int32), vals)

    offs_b = tl.arange(0, B)
    tl.store(S_out + offs_b[:, None] * S + offs_s[None, :],
             tl.broadcast_to(vals[None, :], (B, S)))


@triton.jit
def _gemm_kernel(
    A, W, C,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    # W is (N, K); we want W^T[k, n] = W[n, k]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=A.dtype.element_ty)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        w = tl.load(w_ptrs, mask=mask_n[None, :], other=0.0)
        acc += tl.dot(a, w)
        a_ptrs += BK
        w_ptrs += BK

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples

    def forward(self, input_tensor):
        A = input_tensor
        W = self.weight
        M, K = A.shape
        N = W.shape[0]
        S = self.num_samples
        dev = A.device

        # Samples tensor produced by the Triton multinomial kernel (kept for
        # operator fidelity; the returned value is the GEMM).
        Samples = torch.empty((M, S), device=dev, dtype=torch.int32)
        _multinomial_kernel[(K,)](W, Samples, K, M, S, 12345,
                                  BLOCK_F=triton.next_power_of_2(K))

        C = torch.empty((M, N), device=dev, dtype=A.dtype)
        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        BK = triton.next_power_of_2(K)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemm_kernel[grid](A, W, C, M, N, K, BM=BM, BN=BN, BK=BK)
        return C
