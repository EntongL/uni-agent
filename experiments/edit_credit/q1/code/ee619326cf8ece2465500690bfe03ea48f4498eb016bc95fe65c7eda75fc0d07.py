import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_2d(Xp, Yp, M, K,
                 BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    """Apply Hardtanh(min_val=0.0, max_val=1.0) to a [M, K] tensor X -> Y."""
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    k_mask = offs_k < K
    mask = m_mask[:, None] & k_mask[None, :]

    ptrs = Xp + offs_m[:, None] * K + offs_k[None, :]
    x = tl.load(ptrs, mask=mask, other=0.0)
    x = tl.maximum(tl.minimum(x, 1.0), 0.0)
    tl.store(Yp + offs_m[:, None] * K + offs_k[None, :], x, mask=mask)


@triton.jit
def _fused_linear_bias(Xp, Wp, Bp, Op,
                       M, N, K,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """
    Compute Y = X @ W^T + B.
    X: [M, K] (row-major, contiguous), already Hardtanh'd.
    W: [N, K] (nn.Linear weight, row-major). W^T[k, n] = W[n, k].
    B: [N].
    Y: [M, N] (row-major).
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    X_ptrs = Xp + offs_m[:, None] * K + offs_k[None, :]
    W_ptrs = Wp + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=Xp.dtype.element_ty)
    for _ in range(0, K, BK):
        k_mask = offs_k < K
        a_mask = m_mask[:, None] & k_mask[None, :]
        b_mask = n_mask[:, None] & k_mask[None, :]
        a = tl.load(X_ptrs, mask=a_mask, other=0.0)
        # b tile is [BN, BK]; we need [BK, BN] -> transpose
        b = tl.load(W_ptrs, mask=b_mask, other=0.0)
        acc += tl.dot(a, tl.trans(b))
        X_ptrs += BK
        W_ptrs += BK

    bias = tl.load(Bp + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    O_ptrs = Op + offs_m[:, None] * N + offs_n[None, :]
    tl.store(O_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.hardtanh = nn.Hardtanh(min_val=0.0, max_val=1.0)
        self.linear = nn.Linear(in_features, out_features)
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        x = x.contiguous()

        # Step 1: Hardtanh clamp (F.hardtanh then self.hardtanh both clamp to [0,1])
        Xh = torch.empty_like(x)
        BM_h, BK_h = 32, 32
        _hardtanh_2d[(triton.cdiv(M, BM_h), triton.cdiv(K, BK_h))](
            x, Xh, M, K, BLOCK_M=BM_h, BLOCK_K=BK_h)

        # Step 2: fused GEMM Y = Xh @ W^T + b
        Y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM, BN, BK = 32, 32, 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_linear_bias[grid](Xh, self.linear.weight, self.linear.bias, Y,
                                 M, N, K, BM=BM, BN=BN, BK=BK)
        return Y
