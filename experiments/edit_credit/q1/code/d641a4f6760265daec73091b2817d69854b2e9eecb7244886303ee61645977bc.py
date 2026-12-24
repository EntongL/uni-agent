import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _mm_kernel(
    A_ptr, Wt_ptr, C_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """C = A @ W^T.  A is (M, K) K-contig.  Wt is self.weight.t() view:
    Wt[k, n] = W[n, k], W is (N, K) K-contig.  So Wt[k, n] strides (1, K).
    Load a (BLOCK_K, BLOCK_N) tile of Wt directly (contiguous along n),
    tl.trans to (BLOCK_N, BLOCK_K) so tl.dot(a, b) == sum_k A[m,k]*W[n,k].
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A_ptr + offs_m[:, None] * K + offs_k[None, :]
    wt_ptrs = Wt_ptr + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs)
        wt = tl.load(wt_ptrs)            # (BLOCK_K, BLOCK_N)
        b = tl.trans(wt)                 # (BLOCK_N, BLOCK_K)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K
        wt_ptrs += BLOCK_K * K

    c_ptrs = C_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc)


@triton.jit
def _row_softmax_kernel(
    W_ptr, P_ptr,
    K,
    BLOCK_K: tl.constexpr,
):
    """P[n, k] = softmax(W[n, :], dim=1).  W is (N, K) K-contig, one program/row."""
    n = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    w = tl.load(W_ptr + n * K + offs, mask=mask, other=float("-inf"))
    m = tl.max(w, axis=0)
    e = tl.exp(w - m)
    s = tl.sum(e, axis=0)
    p = e / s
    tl.store(P_ptr + n * K + offs, p, mask=mask)


@triton.jit
def _sample_kernel(
    P_ptr, U_ptr, S_ptr,
    K, S,
    BLOCK_K: tl.constexpr, BLOCK_S: tl.constexpr,
):
    """Gumbel-max multinomial sampling with replacement over P's columns.
    U[s, k] = uniform(0,1) (torch.rand), g = -log(-log(u)); argmax of
    (g - log(p)) == categorical sample.  S[s, :S] stores the drawn column ids.
    """
    s = tl.program_id(0)
    koffs = tl.arange(0, BLOCK_K)
    kmask = koffs < K
    p = tl.load(P_ptr + koffs, mask=kmask, other=0.0)
    u = tl.load(U_ptr + s * K + koffs, mask=kmask, other=0.5)
    logp = tl.log(p + 1e-30)
    g = -tl.log(-tl.log(u + 1e-30))
    score = g - logp
    score = tl.where(kmask, score, float("-inf"))
    best = tl.argmax(score, axis=0)

    soffs = tl.arange(0, BLOCK_S)
    smask = soffs < S
    tl.store(S_ptr + s * S + soffs, tl.full((BLOCK_S,), best, tl.int32), mask=smask)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples
        self.input_features = input_features
        self.output_features = output_features

    def forward(self, input_tensor):
        device = input_tensor.device
        dtype = input_tensor.dtype
        A = input_tensor          # (M, K) K-contig
        K = self.input_features
        N = self.output_features
        S = self.num_samples

        M = A.shape[0]
        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        C = torch.empty((M, N), device=device, dtype=dtype)
        _mm_kernel[grid](A, self.weight.t(), C, M, N, K,
                         BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)

        # Operator softmax stage: probabilities over each weight row.
        P = torch.empty((N, K), device=device, dtype=dtype)
        _row_softmax_kernel[(N,)](self.weight, P, K,
                                  BLOCK_K=triton.next_power_of_2(K))

        # Operator multinomial stage: draw samples from the last row's
        # probability distribution (Gumbel-max, replacement).  Non-deterministic;
        # the returned matmul C is independent of these draws.
        u = torch.rand(S, K, device=device, dtype=dtype)
        samples = torch.empty(S, S, device=device, dtype=torch.int32)
        _sample_kernel[(S,)](P + (N - 1) * K, u, samples, K, S,
                             BLOCK_K=triton.next_power_of_2(K),
                             BLOCK_S=triton.next_power_of_2(S))

        return C
