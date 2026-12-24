import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Kernel 1: GEMM  Y = X @ W^T + b
#   X : (M, K)   row major, contiguous
#   W : (N, K)   row major (nn.Linear weight shape out_features x in_features)
#   b : (N,)
#   Y : (M, N)
# Each program computes a (BM x BN) tile of Y.
# ---------------------------------------------------------------------------
@triton.jit
def _gemm_linear_bias(Xp, Wp, Bp, Yp,
                      M, N, K,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    # X[offs_m, offs_k]: Xp + offs_m[:,None]*K + offs_k[None,:]
    X_base = Xp + offs_m[:, None] * K + offs_k[None, :]
    # W^T tile (BK, BN) = W[offs_n, offs_k]^T ; W row-major (N,K): W[n,k] at Wp + n*K + k
    W_base = Wp + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=Xp.dtype.element_ty)
    for _k in tl.range(0, K, BK):
        a = tl.load(X_base + _k,
                    mask=(offs_m[:, None] < M) & ((offs_k + _k)[None, :] < K), other=0.0)
        b = tl.load(W_base + _k,
                    mask=(offs_n[None, :] < N) & ((offs_k + _k)[:, None] < K), other=0.0)
        acc = tl.dot(a, b, acc)
        X_base += BK
        W_base += BK

    bmask = offs_n < N
    bias = tl.load(Bp + offs_n, mask=bmask, other=0.0)
    acc = acc + bias[None, :]

    Y_base = Yp + offs_m[:, None] * N + offs_n[None, :]
    ymask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(Y_base, acc, mask=ymask)


# ---------------------------------------------------------------------------
# Kernel 2: out[b, i, j] = relu( X1[b, i] * X2[b, j] )
#   X1 : (B, I)  contiguous
#   X2 : (B, J)  contiguous
#   out: (B, I, J) contiguous
# Grid: (B, cdiv(I, BI), cdiv(J, BJ))
# ---------------------------------------------------------------------------
@triton.jit
def _outer_relu(X1p, X2p, Op,
                B, I, J,
                BI: tl.constexpr, BJ: tl.constexpr):
    pb = tl.program_id(0)
    pi = tl.program_id(1)
    pj = tl.program_id(2)

    offs_i = pi * BI + tl.arange(0, BI)
    offs_j = pj * BJ + tl.arange(0, BJ)

    imask = offs_i < I
    jmask = offs_j < J

    x1 = tl.load(X1p + pb * I + offs_i, mask=imask, other=0.0)  # (BI,)
    x2 = tl.load(X2p + pb * J + offs_j, mask=jmask, other=0.0)  # (BJ,)

    prod = x1[:, None] * x2[None, :]            # (BI, BJ)
    res = tl.maximum(prod, 0.0)                 # relu

    O_base = Op + pb * (I * J) + offs_i[:, None] * J + offs_j[None, :]
    omask = imask[:, None] & jmask[None, :]
    tl.store(O_base, res, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, einsum_equation, in_features1, in_features2, out_features):
        super().__init__()
        self.einsum_equation = einsum_equation
        self.in_features1 = in_features1
        self.in_features2 = in_features2
        self.out_features = out_features
        self.conv1 = nn.Linear(in_features1, out_features)
        self.conv2 = nn.Linear(in_features2, out_features)
        self.relu = nn.ReLU()

    def forward(self, x1, x2):
        dev = x1.device
        B = x1.shape[0]
        K1 = self.conv1.in_features
        K2 = self.conv2.in_features
        N1 = self.conv1.out_features
        N2 = self.conv2.out_features

        w1 = self.conv1.weight          # (N1, K1)
        b1 = self.conv1.bias            # (N1,)
        w2 = self.conv2.weight          # (N2, K2)
        b2 = self.conv2.bias            # (N2,)

        x1c = x1.contiguous()
        x2c = x2.contiguous()
        w1c = w1.contiguous()
        w2c = w2.contiguous()
        b1c = b1.contiguous()
        b2c = b2.contiguous()

        X1 = torch.empty((B, N1), device=dev, dtype=x1c.dtype)
        X2 = torch.empty((B, N2), device=dev, dtype=x2c.dtype)

        BM = 64
        BN = 64
        BK = 64

        grid1 = (triton.cdiv(B, BM), triton.cdiv(N1, BN))
        _gemm_linear_bias[grid1](x1c, w1c, b1c, X1, B, N1, K1,
                                 BM=BM, BN=BN, BK=BK)
        grid2 = (triton.cdiv(B, BM), triton.cdiv(N2, BN))
        _gemm_linear_bias[grid2](x2c, w2c, b2c, X2, B, N2, K2,
                                 BM=BM, BN=BN, BK=BK)

        out = torch.empty((B, N1, N2), device=dev, dtype=x1c.dtype)

        BI = 64
        BJ = 64
        grid3 = (B, triton.cdiv(N1, BI), triton.cdiv(N2, BJ))
        _outer_relu[grid3](X1, X2, out, B, N1, N2, BI=BI, BJ=BJ)

        return out
