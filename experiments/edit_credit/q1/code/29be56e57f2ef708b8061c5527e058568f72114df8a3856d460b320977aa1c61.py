import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ---- Layer 1: H1 = relu(x @ W1^T + b1),  x:(M,K) W1:(N,K) b1:(N,) H1:(M,N) ----
@triton.jit
def _layer1_kernel(X, W, B, H, M, K, N,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_ptrs = X + rm[:, None] * K + rk[None, :]
    b_ptrs = W + rn[:, None] * K + rk[None, :]
    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, tl.trans(b), acc)
        a_ptrs += BK
        b_ptrs += BK
    bias = tl.load(B + rn)
    h = tl.maximum(acc + bias[None, :], 0.0)
    tl.store(H + rm[:, None] * N + rn[None, :], h)


# ---- Layer 2: H2 = relu(H1 @ W2^T + b2),  H1:(M,K) W2:(N,K) b2:(N,) H2:(M,N) ----
@triton.jit
def _layer2_kernel(H1, W, B, H2, M, K, N,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_ptrs = H1 + rm[:, None] * K + rk[None, :]
    b_ptrs = W + rn[:, None] * K + rk[None, :]
    acc = tl.zeros((BM, BN), dtype=H1.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, tl.trans(b), acc)
        a_ptrs += BK
        b_ptrs += BK
    bias = tl.load(B + rn)
    h = tl.maximum(acc + bias[None, :], 0.0)
    tl.store(H2 + rm[:, None] * N + rn[None, :], h)


# ---- Layer 3: O = H2 @ W3^T + b3,  H2:(M,K) W3:(N,K) b3:(N,) O:(M,N) ----
@triton.jit
def _layer3_kernel(H2, W, B, O, M, K, N,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_ptrs = H2 + rm[:, None] * K + rk[None, :]
    b_ptrs = W + rn[:, None] * K + rk[None, :]
    acc = tl.zeros((BM, BN), dtype=H2.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, tl.trans(b), acc)
        a_ptrs += BK
        b_ptrs += BK
    bias = tl.load(B + rn)
    o = acc + bias[None, :]
    tl.store(O + rm[:, None] * N + rn[None, :], o)


def _run_layer(X, W, B, out_M, K, N, kernel, BM, BN, BK):
    H = torch.empty((out_M, N), device=X.device, dtype=X.dtype)
    grid = (triton.cdiv(out_M, BM), triton.cdiv(N, BN))
    kernel[grid](X, W, B, H, out_M, K, N, BM=BM, BN=BN, BK=BK)
    return H


class ModelNew(nn.Module):
    def __init__(self, input_shape, output_size):
        super().__init__()
        self.sequential = nn.Sequential(
            nn.Linear(input_shape[1], 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, output_size),
        )

    def forward(self, x1, x2):
        lin1 = self.sequential[0]
        lin2 = self.sequential[2]
        lin3 = self.sequential[4]
        W1, b1 = lin1.weight, lin1.bias
        W2, b2 = lin2.weight, lin2.bias
        W3, b3 = lin3.weight, lin3.bias

        M, K = x1.shape
        N1 = W1.shape[0]
        N2 = W2.shape[0]
        N3 = W3.shape[0]

        BM = 32
        BN1 = 128
        BN2 = 128
        BN3 = 32
        BK = 64

        h1 = _run_layer(x1, W1, b1, M, K, N1, _layer1_kernel, BM, BN1, BK)
        h2 = _run_layer(h1, W2, b2, M, N1, N2, _layer2_kernel, BM, BN2, BK)
        o1 = _run_layer(h2, W3, b3, M, N2, N3, _layer3_kernel, BM, BN3, BK)

        h1b = _run_layer(x2, W1, b1, M, K, N1, _layer1_kernel, BM, BN1, BK)
        h2b = _run_layer(h1b, W2, b2, M, N1, N2, _layer2_kernel, BM, BN2, BK)
        o2 = _run_layer(h2b, W3, b3, M, N2, N3, _layer3_kernel, BM, BN3, BK)

        return F.cosine_similarity(o1, o2, dim=1)
