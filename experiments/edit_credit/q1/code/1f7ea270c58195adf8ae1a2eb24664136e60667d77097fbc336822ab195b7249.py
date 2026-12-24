import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_linear(Xp, Wp, Bp, Op,
                     M, N, K,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """
    Fused:  Y = Hardtanh_01(X) @ W^T + B   (nn.Linear weight layout [N, K])

    X: [M, K] row-major, raw input (clamp to [0,1] applied inside the K-loop).
    W: [N, K] row-major (nn.Linear weight).  W^T[k, n] = W[n, k].
    B: [N].
    Y: [M, N] row-major.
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
        # Hardtanh(min_val=0.0, max_val=1.0): clamp each element into [0, 1]
        a = tl.maximum(tl.minimum(a, 1.0), 0.0)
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
        W = self.linear.weight
        b = self.linear.bias

        Y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        # Small GEMM on NPU: fewer, larger programs overlap the vendor
        # fused hardtanh+gemm better than many tiny 32^3 tiles.
        BM, BN, BK = 128, 64, 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _hardtanh_linear[grid](x, W, b, Y, M, N, K, BM=BM, BN=BN, BK=BK)
        return Y
