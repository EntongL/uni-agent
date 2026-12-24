import torch
import torch.nn as nn
import triton
import triton.language as tl


# Row-wise softmax over K columns.  W: (N, K) -> P: (N, K).  Each program does one row.
@triton.jit
def _row_softmax(W, P, K, BM: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BM)
    mask = offs < K
    x = tl.load(W + row * K + offs, mask=mask, other=float("-inf"))
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    p = e / s
    tl.store(P + row * K + offs, p, mask=mask)


# P^T @ X :  C: (M, N) = (X: MxK) @ (P: NxK)^T .  acc fp32, BK = K (constexpr), one tile.
@triton.jit
def _mm(P, X, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    pm = offs_k[None, :] * N + offs_n[:, None]      # P[n, k]
    xm = offs_m[:, None] * K + offs_k[None, :]      # X[i, k]
    a = tl.load(P + pm)                             # (BN, BK)
    b = tl.load(X + xm)                             # (BM, BK)
    acc = tl.dot(a, tl.trans(b))                    # (BN, BM) fp32
    cm = offs_m[None, :] * N + offs_n[:, None]      # C[i, j]
    tl.store(C + cm, tl.trans(acc))


def _forward(x, W, M, K, N, dev, dt):
    P = torch.empty((N, K), device=dev, dtype=dt)
    _row_softmax[(N,)](W, P, K, BM=K)
    C = torch.empty((M, N), device=dev, dtype=dt)
    BM = BN = 16
    _mm[(M // BM, N // BN)](P, x, C, M, N, K, BM=BM, BN=BN, BK=K)
    return C


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples
        self.input_features = input_features
        self.output_features = output_features

    def forward(self, input_tensor):
        x = input_tensor.contiguous()
        W = self.weight.contiguous()
        M = x.shape[0]
        K = self.input_features
        N = self.output_features
        return _forward(x, W, M, K, N, x.device, x.dtype)
