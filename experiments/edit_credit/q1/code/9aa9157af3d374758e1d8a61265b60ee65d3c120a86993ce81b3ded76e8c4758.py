import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _transpose_kernel(
    SRC_ptr, DST_ptr,
    SRC_M, SRC_N, DST_M, DST_N,
    BM: tl.constexpr, BN: tl.constexpr,
    NPB: tl.constexpr,
):
    """DST = SRC^T.  SRC (SRC_M, SRC_N) row-major -> DST (DST_M, DST_N) row-major.
    1D grid of NPB=ceil(SRC_N/BN) programs; each does one full column-strip
    (SRC_M x BN) and writes a full row-strip (BM x SRC_M) of DST, so only one
    program writes any DST tile (no race)."""
    pid = tl.program_id(0)
    col_base = pid * BN
    c_offs = col_base + tl.arange(0, BN)
    for mb in range(0, SRC_M, BM):
        r_offs = mb + tl.arange(0, BM)
        tile = tl.load(SRC_ptr + r_offs[:, None] * SRC_N + c_offs[None, :])  # (BM, BN)
        dst_row = c_offs
        dst_col = r_offs
        tl.store(DST_ptr + dst_row[:, None] * DST_N + dst_col[None, :], tile)


@triton.jit
def _mm_kernel(
    A_ptr, B_ptr, C_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    """C = A @ B^T,  A (M, K) row-major, B (N, K) row-major, C (M, N) f32.
    Standard fp32 tl.dot GEMM; b_tile = load B[n, k] then tl.trans -> (BK, BN)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A_ptr + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.trans(tl.load(b_ptrs))
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        b_ptrs += BK

    tl.store(C_ptr + offs_m[:, None] * N + offs_n[None, :], acc)


@triton.jit
def _row_softmax_kernel(
    W_ptr, P_ptr,
    K,
    BK: tl.constexpr,
):
    """P[n, k] = softmax(W[n, :], dim=1).  W (N, K) row-major, one program/row."""
    n = tl.program_id(0)
    offs = tl.arange(0, BK)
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
    BK: tl.constexpr, BS: tl.constexpr,
):
    """Gumbel-max multinomial (with replacement) over P's columns.
    U[s, k] = uniform(0,1); g = -log(-log(u)); argmax(g - log p) = categorical
    draw.  S[s, :S] stores the drawn column ids."""
    s = tl.program_id(0)
    koffs = tl.arange(0, BK)
    kmask = koffs < K
    p = tl.load(P_ptr + koffs, mask=kmask, other=0.0)
    u = tl.load(U_ptr + s * K + koffs, mask=kmask, other=0.5)
    logp = tl.log(p + 1e-30)
    g = -tl.log(-tl.log(u + 1e-30))
    score = g - logp
    score = tl.where(kmask, score, float("-inf"))
    best = tl.argmax(score, axis=0)

    soffs = tl.arange(0, BS)
    smask = soffs < S
    tl.store(S_ptr + s * S + soffs, tl.full((BS,), best, tl.int32), mask=smask)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples
        self.input_features = input_features
        self.output_features = output_features

    def forward(self, input_tensor):
        device = input_tensor.device
        A = input_tensor.float()      # (M, K)
        W = self.weight.float()       # (N, K)
        M, K = A.shape
        N = self.output_features
        S = self.num_samples

        # --- operator mm stage: result = input_tensor @ weight.t() = A @ B^T ---
        B = torch.empty((N, K), device=device, dtype=torch.float32)
        _transpose_kernel[(N,)](W, B, N, K, N, K,
                                BM=64, BN=64, NPB=triton.cdiv(K, 64))
        C = torch.empty((M, N), device=device, dtype=torch.float32)
        _mm_kernel[(triton.cdiv(M, 64), triton.cdiv(N, 64))](
            A, B, C, M, N, K, BM=64, BN=64, BK=64)

        # --- operator softmax stage: probabilities over each weight row ---
        P = torch.empty((N, K), device=device, dtype=torch.float32)
        _row_softmax_kernel[(N,)](W, P, K, BK=triton.next_power_of_2(K))

        # --- operator multinomial stage: categorical draws from the last row ---
        u = torch.rand(S, K, device=device, dtype=torch.float32)
        samples = torch.empty(S, S, device=device, dtype=torch.int32)
        _sample_kernel[(S,)](P + (N - 1) * K, u, samples, K, S,
                             BK=triton.next_power_of_2(K),
                             BS=triton.next_power_of_2(S))

        return C
