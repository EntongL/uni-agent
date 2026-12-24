import torch
import torch.nn as nn
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Fused Linear(1) + ReLU + Softmax(dim=1) + Hardtanh(-1,1)
#   y[n, j] = clamp( relu(x @ W1^T + b1) -> softmax over j -> clamp to [-1,1]
# One program handles a whole row (n).  K = input_size, M = hidden_size.
# ----------------------------------------------------------------------------
@triton.jit
def _linear_relu_softmax_hardtanh(
    X, W1, B1, Y,
    K, M,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M

    acc = tl.zeros((BM,), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_kk = k0 + offs_k
        mask_k = offs_kk < K
        x = tl.load(X + pid_n * K + offs_kk, mask=mask_k, other=0.0)
        w = tl.load(W1 + offs_m[:, None] * K + offs_kk[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        acc += tl.sum(x[None, :] * w, axis=1)

    bias = tl.load(B1 + offs_m, mask=mask_m, other=0.0)
    acc += bias
    acc = tl.maximum(acc, 0.0)  # ReLU

    row_max = tl.max(acc, axis=0)
    e = tl.exp(acc - row_max)
    denom = tl.sum(e, axis=0)
    s = e / denom
    s = tl.minimum(tl.maximum(s, -1.0), 1.0)  # Hardtanh(-1, 1)

    tl.store(Y + pid_n * M + offs_m, s, mask=mask_m)


# ----------------------------------------------------------------------------
# Linear(2):  out[n, c] = sum_j y[n, j] * W2[c, j] + b2[c]
#   K = hidden_size, N = num_classes.
# ----------------------------------------------------------------------------
@triton.jit
def _linear2(
    Y, W2, B2, OUT,
    K, N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_c = pid_c * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_c = offs_c < N

    acc = tl.zeros((BN,), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_kk = k0 + offs_k
        mask_k = offs_kk < K
        y = tl.load(Y + pid_n * K + offs_kk, mask=mask_k, other=0.0)
        w = tl.load(W2 + offs_c[:, None] * K + offs_kk[None, :],
                    mask=mask_c[:, None] & mask_k[None, :], other=0.0)
        acc += tl.sum(y[None, :] * w, axis=1)

    bias = tl.load(B2 + offs_c, mask=mask_c, other=0.0)
    acc += bias

    tl.store(OUT + pid_n * N + offs_c, acc, mask=mask_c)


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
        N = self.num_classes

        W1 = self.fc1.weight          # [M, K]
        B1 = self.fc1.bias            # [M]
        W2 = self.fc2.weight          # [N, M]
        B2 = self.fc2.bias            # [N]

        Y = torch.empty((batch, M), dtype=x.dtype, device=x.device)
        OUT = torch.empty((batch, N), dtype=x.dtype, device=x.device)

        # Fused Linear1 + ReLU + Softmax + Hardtanh
        _linear_relu_softmax_hardtanh[(batch, triton.cdiv(M, 64))](
            x, W1, B1, Y, K, M, BM=64, BN=64, BK=64,
        )

        # Linear2
        _linear2[(batch, triton.cdiv(N, 32))](
            Y, W2, B2, OUT, M, N, BM=32, BN=32, BK=64,
        )

        return OUT
