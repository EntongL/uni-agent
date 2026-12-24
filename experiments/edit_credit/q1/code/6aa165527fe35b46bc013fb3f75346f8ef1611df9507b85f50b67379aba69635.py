import torch
import torch.nn as nn
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Stage 1: fused Linear(1) + ReLU + Softmax(dim=1) + Hardtanh(-1, 1)
#   z[n, m] = x[n, :] @ W1^T + b1[m]           (Linear, W1 is [M, K])
#   a = relu(z)
#   s = softmax(a, dim=1)                       (per row over m)
#   y = clamp(s, -1, 1)                         (Hardtanh)
# One program computes a (BM, BN) tile of z, accumulates the row max/sum,
# then emits the normalized, clamped softmax tile.
# ----------------------------------------------------------------------------
@triton.jit
def _stage1(
    X, W1, B1, Y,
    N, K, M,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_n = pid_n * BM + tl.arange(0, BM)
    offs_m = pid_m * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_n = offs_n < N
    mask_m = offs_m < M

    x_ptrs = X + offs_n[:, None] * K + offs_k[None, :]
    w_ptrs = W1 + offs_m[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs, mask=mask_n[:, None], other=0.0)
        b = tl.load(w_ptrs, mask=mask_m[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B1 + offs_m, mask=mask_m, other=0.0)
    acc += bias[None, :]
    acc = tl.maximum(acc, 0.0)  # ReLU

    row_max = tl.max(acc, axis=1)
    e = tl.exp(acc - row_max[:, None])
    row_sum = tl.sum(e, axis=1)
    s = e / row_sum[:, None]
    s = tl.minimum(tl.maximum(s, -1.0), 1.0)  # Hardtanh(-1, 1)

    y_ptrs = Y + offs_n[:, None] * M + offs_m[None, :]
    tl.store(y_ptrs, s.to(Y.dtype.element_ty), mask=mask_n[:, None] & mask_m[None, :])


# ----------------------------------------------------------------------------
# Stage 2: Linear(2):  out[n, c] = y[n, :] @ W2^T + b2[c]   (W2 is [C, M])
# ----------------------------------------------------------------------------
@triton.jit
def _stage2(
    Y, W2, B2, OUT,
    N, M, C,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_n = pid_n * BM + tl.arange(0, BM)
    offs_c = pid_c * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_n = offs_n < N
    mask_c = offs_c < C

    y_ptrs = Y + offs_n[:, None] * M + offs_k[None, :]
    w_ptrs = W2 + offs_c[None, :] * M + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, M, BK):
        a = tl.load(y_ptrs, mask=mask_n[:, None], other=0.0)
        b = tl.load(w_ptrs, mask=mask_c[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        y_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B2 + offs_c, mask=mask_c, other=0.0)
    acc += bias[None, :]

    out_ptrs = OUT + offs_n[:, None] * C + offs_c[None, :]
    tl.store(out_ptrs, acc.to(OUT.dtype.element_ty), mask=mask_n[:, None] & mask_c[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = x.contiguous()
        batch, K = x.shape
        M = self.hidden_size
        C = self.num_classes

        W1 = self.fc1.weight          # [M, K]
        B1 = self.fc1.bias            # [M]
        W2 = self.fc2.weight          # [C, M]
        B2 = self.fc2.bias            # [C]

        Y = torch.empty((batch, M), dtype=x.dtype, device=x.device)
        OUT = torch.empty((batch, C), dtype=x.dtype, device=x.device)

        _stage1[(triton.cdiv(batch, 16), triton.cdiv(M, 64))](
            x, W1, B1, Y, batch, K, M, BM=16, BN=64, BK=64,
        )
        _stage2[(triton.cdiv(batch, 16), triton.cdiv(C, 16))](
            Y, W2, B2, OUT, batch, M, C, BM=16, BN=16, BK=64,
        )

        return OUT
