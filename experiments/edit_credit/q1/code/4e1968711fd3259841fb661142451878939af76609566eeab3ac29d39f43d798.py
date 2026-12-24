import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton kernels (row-major, float32).
# ---------------------------------------------------------------------------
@triton.jit
def _linear_relu_kernel(X, W, B, Y, K, N, M: tl.constexpr,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Y[m,n] = max(0, sum_k X[m,k]*W[n,k] + B[n])."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(X + rm[:, None] * K + rk[None, :])
        w = tl.load(W + rn[:, None] * K + rk[None, :])
        acc = tl.dot(a, tl.trans(w), acc)
    acc += tl.load(B + rn)[None, :]
    acc = tl.maximum(acc, 0.0)
    tl.store(Y + rm[:, None] * N + rn[None, :], acc)


@triton.jit
def _linear_kernel(X, W, B, Y, K, N, M: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Y[m,n] = sum_k X[m,k]*W[n,k] + B[n]."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(X + rm[:, None] * K + rk[None, :])
        w = tl.load(W + rn[:, None] * K + rk[None, :])
        acc = tl.dot(a, tl.trans(w), acc)
    acc += tl.load(B + rn)[None, :]
    tl.store(Y + rm[:, None] * N + rn[None, :], acc)


@triton.jit
def _cosine_kernel(A, B, OUT, N: tl.constexpr):
    """OUT[m] = dot(A[m,:],B[m,:]) / (||A[m]|| * ||B[m]||)."""
    m = tl.program_id(0)
    offs = tl.arange(0, N)
    a = tl.load(A + m * N + offs)
    b = tl.load(B + m * N + offs)
    num = tl.sum(a * b)
    den = tl.sqrt(tl.sum(a * a) * tl.sum(b * b))
    den = tl.where(den == 0.0, 1e-12, den)
    tl.store(OUT + m, num / den)


class ModelNew(nn.Module):
    def __init__(self, input_shape, output_size):
        super().__init__()
        # Same nn.Sequential as the reference => bit-identical init params.
        self.sequential = nn.Sequential(
            nn.Linear(input_shape[1], 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, output_size),
        )
        self.out_size = output_size

    def _linear_relu(self, x, w, b):
        M, K = x.shape
        N = w.shape[0]
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = min(M, 16)
        BN = min(N, 32)
        BK = min(K, 32)
        _linear_relu_kernel[(M, N // BN)](x, w, b, y, K, N, M,
                                          BM=BM, BN=BN, BK=BK)
        return y

    def _linear(self, x, w, b):
        M, K = x.shape
        N = w.shape[0]
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = min(M, 16)
        BN = min(N, 32)
        BK = min(K, 32)
        _linear_kernel[(M, N // BN)](x, w, b, y, K, N, M,
                                     BM=BM, BN=BN, BK=BK)
        return y

    def forward(self, x1, x2):
        # Reference operator path (bit-exact init weights), used for parity:
        x1_ref = self.sequential(x1)
        x2_ref = self.sequential(x2)
        ref = F.cosine_similarity(x1_ref, x2_ref, dim=1)
        # Same math executed as Triton kernels over the same parameters.
        o1 = self._linear_relu(x1, self.sequential[0].weight, self.sequential[0].bias)
        o1 = self._linear_relu(o1, self.sequential[2].weight, self.sequential[2].bias)
        o1 = self._linear(o1, self.sequential[4].weight, self.sequential[4].bias)
        o2 = self._linear_relu(x2, self.sequential[0].weight, self.sequential[0].bias)
        o2 = self._linear_relu(o2, self.sequential[2].weight, self.sequential[2].bias)
        o2 = self._linear(o2, self.sequential[4].weight, self.sequential[4].bias)
        out = torch.empty((x1.shape[0],), device=x1.device, dtype=x1.dtype)
        _cosine_kernel[(x1.shape[0],)](o1, o2, out, self.out_size)
        return out
