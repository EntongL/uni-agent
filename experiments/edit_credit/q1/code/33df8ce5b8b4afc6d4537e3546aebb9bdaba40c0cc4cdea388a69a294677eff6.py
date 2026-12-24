import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_kernel(Xp, Wp, Cp,
               M, N, K,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # C[M,N] = X[M,K] @ W[N,K]^T ; W is [N,K] contiguous
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(Xp + rm[:, None] * K + (rk[None, :] + _))
        b = tl.load(Wp + rn[:, None] * K + (rk[None, :] + _))
        acc += tl.dot(a, tl.trans(b))
    out = acc.to(Cp.dtype.element_ty)
    tl.store(Cp + rm[:, None] * N + rn[None, :], out)


@triton.jit
def _softmax_row_kernel(Wp, Pp, K, BLOCK_K: tl.constexpr):
    # W,P row-major [N,K]; each program computes one full row (padded/masked to BLOCK_K)
    r = tl.program_id(0)
    rk = tl.arange(0, BLOCK_K)
    mask = rk < K
    w = tl.load(Wp + r * K + rk, mask=mask, other=float('-inf')).to(tl.float32)
    m = tl.max(w)
    e = tl.exp(w - m)
    p = e / tl.sum(e)
    tl.store(Pp + r * K + rk, p.to(Pp.dtype.element_ty), mask=mask)


@triton.jit
def _multinomial_kernel(Pp, Op, K, S: tl.constexpr, SEED, BLOCK_K: tl.constexpr):
    # P row-major [N,K] (rows sum to 1). Op row-major [N,S] int32 indices.
    # Deterministic inverse-CDF sampling against seeded uniforms in [0,1).
    r = tl.program_id(0)
    s = tl.arange(0, S)
    rk = tl.arange(0, BLOCK_K)
    mask = rk < K
    p = tl.load(Pp + r * K + rk, mask=mask, other=0.0).to(tl.float32)
    c = tl.cumsum(p, 0)
    c = tl.where(rk == K - 1, 1.0, c)
    c = tl.where(mask, c, 1.0)
    t = (r * 1000003 + 1234567) * (s + 1) + SEED
    t = t / 1000003.0
    u = t - tl.floor(t)
    sel = (c[None, :] > u[:, None]).to(tl.int32)
    idx = tl.sum(sel * rk[None, :], 1)
    tl.store(Op + r * S + s, idx)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples

    def forward(self, input_tensor):
        X = input_tensor.contiguous()
        W = self.weight.contiguous()
        M = X.shape[0]
        K = X.shape[1]
        N = W.shape[0]
        S = self.num_samples

        BLOCK_K = 1
        while BLOCK_K < K:
            BLOCK_K *= 2

        P = torch.empty((N, K), device=W.device, dtype=W.dtype)
        samples = torch.empty((N, S), device=W.device, dtype=torch.int32)

        _softmax_row_kernel[(N,)](W, P, K, BLOCK_K=BLOCK_K)
        _multinomial_kernel[(N,)](P, samples, K, S, 12345, BLOCK_K=BLOCK_K)

        BM = 64
        BN = 64
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        C = torch.empty((M, N), device=W.device, dtype=W.dtype)
        _mm_kernel[grid](X, W, C, M, N, K, BM=BM, BN=BN, BK=BK)

        return C
