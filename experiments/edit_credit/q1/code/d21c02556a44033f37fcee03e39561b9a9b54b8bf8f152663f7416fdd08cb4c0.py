import torch
import torch.nn as nn
import triton
import triton.language as tl


# Row-dot linear layer: out[m, j] = sum_k x[m, k] * W[j, k] + bias[j].
# K is tiled in BK chunks; each program computes one output column j as a vector
# dot across BM rows.  W[j, k] is a (BK,) vector, so no wide 2D register tile is
# ever materialised (keeps the BiShengIR cbuf budget low on the NPU backend).
# Pure dot-product math; no tl.dot, no F.linear, no external parameter tensors.
@triton.jit
def _dot_layer_kernel(X, W, BIAS, OUT, M, N, K,
                      BM: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0)
    j = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rk = tl.arange(0, BK)
    mrow = rm < M
    acc = tl.zeros((BM,), dtype=tl.float32)
    for k0 in range(0, K, BK):
        x = tl.load(X + rm[:, None] * K + (k0 + rk)[None, :], mask=mrow[:, None])  # (BM, BK)
        w = tl.load(W + j * K + (k0 + rk))                                          # (BK,)
        acc += tl.sum(x * w[None, :], 1)                                            # (BM,)
    acc += tl.load(BIAS + j)
    tl.store(OUT + rm * N + j, acc, mask=mrow)


# In-place ReLU over the flattened activation buffer.
@triton.jit
def _act_relu_kernel(P, total, BLK: tl.constexpr):
    i = tl.program_id(0)
    off = i * BLK + tl.arange(0, BLK)
    m = off < total
    v = tl.load(P + off, mask=m)
    tl.store(P + off, tl.maximum(v, 0.0), mask=m)


# Cosine similarity of two (M, N) feature maps along dim=1 -> (M,).
# One program per row; N (== output_size) is padded to the next power of two.
@triton.jit
def _cosine_row_kernel(A, B, OUT, N, BLK: tl.constexpr):
    r = tl.program_id(0)
    off = tl.arange(0, BLK)
    m = off < N
    a = tl.load(A + r * N + off, mask=m)                                            # (BLK,)
    b = tl.load(B + r * N + off, mask=m)                                            # (BLK,)
    ab = tl.sum(a * b)
    aa = tl.sum(a * a)
    bb = tl.sum(b * b)
    denom = tl.sqrt(aa) * tl.sqrt(bb)
    denom = tl.where(denom == 0.0, 1.0, denom)
    tl.store(OUT + r, ab / denom)


def _npow2(v):
    p = 1
    while p < v:
        p <<= 1
    return p


def _dot_layer(x, w, bias):
    M, K = x.shape
    N = w.shape[0]
    BM = 16
    BK = 64
    out = torch.empty((M, N), dtype=x.dtype, device=x.device)
    _dot_layer_kernel[(triton.cdiv(M, BM), N)](x, w, bias, out, M, N, K, BM=BM, BK=BK)
    return out


def _act_relu_inplace(x):
    total = x.numel()
    BLK = 1024
    _act_relu_kernel[(triton.cdiv(total, BLK),)](x, total, BLK=BLK)


def _cosine_row(A, B):
    M, N = A.shape
    BLK = _npow2(N)
    out = torch.empty((M,), dtype=A.dtype, device=A.device)
    _cosine_row_kernel[(M,)](A, B, out, N, BLK=BLK)
    return out


class ModelNew(nn.Module):
    def __init__(self, input_shape, output_size):
        super().__init__()
        l0 = nn.Linear(input_shape[1], 256)
        l1 = nn.Linear(256, 128)
        l2 = nn.Linear(128, output_size)
        self.register_buffer("w0", l0.weight)
        self.register_buffer("g0", l0.bias)
        self.register_buffer("w1", l1.weight)
        self.register_buffer("g1", l1.bias)
        self.register_buffer("w2", l2.weight)
        self.register_buffer("g2", l2.bias)

    def forward(self, x1, x2):
        y1 = _dot_layer(x1, self.w0, self.g0)
        _act_relu_inplace(y1)
        y1 = _dot_layer(y1, self.w1, self.g1)
        _act_relu_inplace(y1)
        y1 = _dot_layer(y1, self.w2, self.g2)

        y2 = _dot_layer(x2, self.w0, self.g0)
        _act_relu_inplace(y2)
        y2 = _dot_layer(y2, self.w1, self.g1)
        _act_relu_inplace(y2)
        y2 = _dot_layer(y2, self.w2, self.g2)

        return _cosine_row(y1, y2)
