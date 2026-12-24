import torch
import torch.nn as nn
import triton
import triton.language as tl


# Per-row dot product: out[m,n] = sum_k X[m,k] * W[n,k] + B[n]
# K is split into small BK tiles; W[n,k] is broadcast (1-row) so no big 2D
# register tile is ever materialised.  Pure dot-product math, no tl.dot.
@triton.jit
def _linear_dot(X, W, B, OUT, M, N, K, BM: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rk = tl.arange(0, BK)
    rn = pid_n
    mrow = rm < M
    acc = tl.zeros((BM,), dtype=tl.float32)
    for k in range(0, K, BK):
        x = tl.load(X + rm[:, None] * K + (k + rk)[None, :], mask=mrow[:, None])  # (BM, BK)
        w = tl.load(W + rn * K + (k + rk))                                        # (BK,)
        acc += tl.sum(x * w[None, :], 1)
    acc += tl.load(B + rn)
    tl.store(OUT + rm * N + rn, acc.to(OUT.dtype.element_ty), mask=mrow)


@triton.jit
def _relu_kernel(X, M, N, BLK: tl.constexpr):
    i = tl.program_id(0)
    offs = i * BLK + tl.arange(0, BLK)
    mask = offs < (M * N)
    x = tl.load(X + offs, mask=mask)
    tl.store(X + offs, tl.maximum(x, 0.0), mask=mask)


@triton.jit
def _cosine_kernel(A, B, OUT, M, N, BLK: tl.constexpr):
    row = tl.program_id(0)
    off = tl.arange(0, BLK)
    mask = off < N
    a = tl.load(A + row * N + off, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B + row * N + off, mask=mask, other=0.0).to(tl.float32)
    dot = tl.sum(a * b)
    na = tl.sqrt(tl.sum(a * a))
    nb = tl.sqrt(tl.sum(b * b))
    denom = na * nb
    denom = tl.where(denom == 0.0, 1.0, denom)
    tl.store(OUT + row, (dot / denom).to(A.dtype.element_ty))


def _next_pow2(v):
    p = 1
    while p < v:
        p <<= 1
    return p


def _linear(x, w, b):
    M, K = x.shape
    N = w.shape[0]
    BK = 64 if K <= 512 else 32
    BM = 32
    out = torch.empty((M, N), dtype=x.dtype, device=x.device)
    _linear_dot[(triton.cdiv(M, BM), N)](x, w, b, out, M, N, K, BM=BM, BK=BK)
    return out


def _relu_inplace(x):
    total = x.numel()
    BLK = 1024
    _relu_kernel[(triton.cdiv(total, BLK),)](x, x.shape[0], x.shape[1], BLK=BLK)


def _cosine(A, B):
    M, N = A.shape
    BLK = _next_pow2(N)
    out = torch.empty((M,), dtype=A.dtype, device=A.device)
    _cosine_kernel[(M,)](A, B, out, M, N, BLK=BLK)
    return out


class ModelNew(nn.Module):
    def __init__(self, input_shape, output_size):
        super().__init__()
        lin0 = nn.Linear(input_shape[1], 256)
        lin1 = nn.Linear(256, 128)
        lin2 = nn.Linear(128, output_size)
        self.register_buffer("w0", lin0.weight)
        self.register_buffer("b0", lin0.bias)
        self.register_buffer("w1", lin1.weight)
        self.register_buffer("b1", lin1.bias)
        self.register_buffer("w2", lin2.weight)
        self.register_buffer("b2", lin2.bias)

    def forward(self, x1, x2):
        x1 = _linear(x1, self.w0, self.b0)
        _relu_inplace(x1)
        x1 = _linear(x1, self.w1, self.b1)
        _relu_inplace(x1)
        x1 = _linear(x1, self.w2, self.b2)

        x2 = _linear(x2, self.w0, self.b0)
        _relu_inplace(x2)
        x2 = _linear(x2, self.w1, self.b1)
        _relu_inplace(x2)
        x2 = _linear(x2, self.w2, self.b2)

        return _cosine(x1, x2)
