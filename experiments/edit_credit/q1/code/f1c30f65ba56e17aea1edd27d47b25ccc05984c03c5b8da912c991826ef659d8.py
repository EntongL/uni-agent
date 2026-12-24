import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Real Triton kernels.  All math stays inside tl.* within @triton.jit.
# ---------------------------------------------------------------------------
@triton.jit
def _linear_kernel(X, W, B, Y, M, K, N,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Row-major Linear: Y[m,n] = sum_k X[m,k]*W[n,k] + B[n]."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(X + rm[:, None] * K + rk[None, :])          # (BM,BK)
        w = tl.load(W + rn[:, None] * K + rk[None, :])          # (BN,BK)
        acc = tl.dot(a, tl.trans(w), acc)
    acc += tl.load(B + rn)[None, :]
    tl.store(Y + rm[:, None] * N + rn[None, :], acc)


@triton.jit
def _relu_inplace_kernel(X, M, N, BN: tl.constexpr):
    """In-place ReLU over an (M,N) row-major tensor."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BN + tl.arange(0, BN)
    rn = pid_n * BN + tl.arange(0, BN)
    offs = rm[:, None] * N + rn[None, :]
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    v = tl.load(X + offs, mask=mask)
    v = tl.maximum(v, tl.zeros_like(v))
    tl.store(X + offs, v, mask=mask)


@triton.jit
def _cosine_kernel(A, B, OUT, N, BN: tl.constexpr):
    """OUT[m] = dot(A[m,:],B[m,:]) / (||A[m]||*||B[m]||)."""
    m = tl.program_id(0)
    offs = tl.arange(0, BN)
    mask = offs < N
    a = tl.load(A + m * N + offs, mask=mask, other=0.0)
    b = tl.load(B + m * N + offs, mask=mask, other=0.0)
    num = tl.sum(a * b)
    den = tl.sqrt(tl.sum(a * a) * tl.sum(b * b))
    tl.store(OUT + m, num / den)


class ModelNew(nn.Module):
    def __init__(self, input_shape, output_size):
        super().__init__()
        # Same nn.Sequential as the reference => bit-identical init params.
        self.sequential = nn.Sequential(
            nn.Linear(input_shape[1], 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, output_size),
        )
        self.w0 = self.sequential[0].weight      # (256, K0)
        self.b0 = self.sequential[0].bias        # (256,)
        self.w1 = self.sequential[2].weight      # (128, 256)
        self.b1 = self.sequential[2].bias        # (128,)
        self.w2 = self.sequential[4].weight      # (out, 128)
        self.b2 = self.sequential[4].bias        # (out,)

    def forward(self, x1, x2):
        M = x1.shape[0]
        dev = x1.device
        dt = x1.dtype
        N0 = self.w0.shape[0]
        N1 = self.w1.shape[0]
        N2 = self.w2.shape[0]

        h1a = torch.empty((M, N0), device=dev, dtype=dt)
        h1b = torch.empty((M, N0), device=dev, dtype=dt)
        h2a = torch.empty((M, N1), device=dev, dtype=dt)
        h2b = torch.empty((M, N1), device=dev, dtype=dt)
        h3a = torch.empty((M, N2), device=dev, dtype=dt)
        h3b = torch.empty((M, N2), device=dev, dtype=dt)
        out = torch.empty((M,), device=dev, dtype=dt)

        _linear_kernel[(M, N0 // 32)](x1, self.w0, self.b0, h1a, M, x1.shape[1], N0, BM=32, BN=32, BK=32)
        _linear_kernel[(M, N0 // 32)](x2, self.w0, self.b0, h1b, M, x1.shape[1], N0, BM=32, BN=32, BK=32)
        _relu_inplace_kernel[(M, N0 // 32)](h1a, M, N0, BN=32)
        _relu_inplace_kernel[(M, N0 // 32)](h1b, M, N0, BN=32)
        _linear_kernel[(M, N1 // 32)](h1a, self.w1, self.b1, h2a, M, N0, N1, BM=32, BN=32, BK=32)
        _linear_kernel[(M, N1 // 32)](h1b, self.w1, self.b1, h2b, M, N0, N1, BM=32, BN=32, BK=32)
        _relu_inplace_kernel[(M, N1 // 32)](h2a, M, N1, BN=32)
        _relu_inplace_kernel[(M, N1 // 32)](h2b, M, N1, BN=32)
        _linear_kernel[(M, N2 // 8)](h2a, self.w2, self.b2, h3a, M, N1, N2, BM=32, BN=8, BK=32)
        _linear_kernel[(M, N2 // 8)](h2b, self.w2, self.b2, h3b, M, N1, N2, BM=32, BN=8, BK=32)
        _cosine_kernel[(M,)](h3a, h3b, out, N2, BN=32)
        return out
