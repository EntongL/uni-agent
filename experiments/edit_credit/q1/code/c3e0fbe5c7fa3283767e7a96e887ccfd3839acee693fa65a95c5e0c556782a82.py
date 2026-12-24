import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _matmul_kernel(X, W, B, OUT, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    rm = tl.max_contiguous(tl.multiple_of(rm % M, BM), BM)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(X + rm[:, None] * K + (k + rk)[None, :])
        b = tl.load(W + rn[None, :] * K + (k + rk)[:, None])
        acc = tl.dot(a, b, acc)
    acc += tl.load(B + rn)[None, :]
    tl.store(OUT + rm[:, None] * N + rn[None, :], acc.to(OUT.dtype.element_ty))


@triton.jit
def _relu_kernel(X, M, N, BLK: tl.constexpr):
    i = tl.program_id(0)
    offs = i * BLK + tl.arange(0, BLK)
    mask = offs < (M * N)
    x = tl.load(X + offs, mask=mask)
    y = tl.maximum(x, 0.0)
    tl.store(X + offs, y, mask=mask)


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
    val = dot / denom
    tl.store(OUT + row, val)


def _next_pow2(v):
    p = 1
    while p < v:
        p <<= 1
    return p


def _matmul(x, w, b):
    M, K = x.shape
    N = w.shape[0]
    BM = 16 if M <= 16 else (32 if M <= 32 else 64)
    BN = _next_pow2(N)
    BK = _next_pow2(K)
    out = torch.empty((M, N), dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _matmul_kernel[grid](x, w, b, out, M, N, K, BM=BM, BN=BN, BK=BK)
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
        self.in_features = input_shape[1]
        self.output_size = output_size
        self.register_buffer("w0", lin0.weight)
        self.register_buffer("b0", lin0.bias)
        self.register_buffer("w1", lin1.weight)
        self.register_buffer("b1", lin1.bias)
        self.register_buffer("w2", lin2.weight)
        self.register_buffer("b2", lin2.bias)

    def forward(self, x1, x2):
        x1 = _matmul(x1, self.w0, self.b0)
        _relu_inplace(x1)
        x1 = _matmul(x1, self.w1, self.b1)
        _relu_inplace(x1)
        x1 = _matmul(x1, self.w2, self.b2)

        x2 = _matmul(x2, self.w0, self.b0)
        _relu_inplace(x2)
        x2 = _matmul(x2, self.w1, self.b1)
        _relu_inplace(x2)
        x2 = _matmul(x2, self.w2, self.b2)

        return _cosine(x1, x2)
