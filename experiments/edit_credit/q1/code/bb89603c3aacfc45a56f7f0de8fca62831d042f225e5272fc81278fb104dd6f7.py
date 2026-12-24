import torch
import torch.nn as nn
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Reference:
#   x -> fc1 (Linear input_size->hidden_size) -> ReLU -> Softmax(dim=1)
#       -> Hardtanh(-1,1) -> fc2 (Linear hidden_size->num_classes)
#
# On the [N, M] tensor, Softmax(dim=1) normalizes along the M (column) axis:
# for each column m,  s[n, m] = exp(z[n,m]-max_n z[n,m]) / sum_n exp(...).
# fc2:  out[n, c] = sum_m y[n, m] * W2[c, m] + b2[c].
#
# The GEMM stages accumulate with an explicit tl.sum over the reduced axis
# (this is the form that runs correctly on this Triton backend).
# ----------------------------------------------------------------------------

# Stage 1: z[n, m] = sum_k x[n,k] * W1[m,k] + b1[m];  out[n,m] = max(z, 0)
@triton.jit
def _linear1_relu(
    X, W1, B1, OUT,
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

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_kk = k0 + offs_k
        mask_k = offs_kk < K
        a = tl.load(X + offs_n[:, None] * K + offs_kk[None, :],
                    mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(W1 + offs_m[None, :] * K + offs_kk[:, None],
                    mask=mask_m[None, :] & mask_k[:, None], other=0.0)
        acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)

    bias = tl.load(B1 + offs_m, mask=mask_m, other=0.0)
    acc += bias[None, :]
    acc = tl.maximum(acc, 0.0)  # ReLU

    tl.store(OUT + offs_n[:, None] * M + offs_m[None, :], acc,
             mask=mask_n[:, None] & mask_m[None, :])


# Stage 2: Softmax(dim=1) + Hardtanh(-1,1).  Softmax reduces over N (axis 0),
# producing an [N, M] result.  The N axis is fully covered by this tile
# (N <= BM), so a single program over all columns handles the whole reduction.
@triton.jit
def _softmax_hardtanh(
    Z, Y,
    N, M,
    BM: tl.constexpr, BN: tl.constexpr,
):
    pid_m = tl.program_id(0)

    offs_n = tl.arange(0, BM)
    offs_m = pid_m * BN + tl.arange(0, BN)

    mask_n = offs_n < N
    mask_m = offs_m < M

    z = tl.load(Z + offs_n[:, None] * M + offs_m[None, :],
                mask=mask_n[:, None] & mask_m[None, :], other=-float("inf"))

    col_max = tl.max(z, axis=0)            # [BN]
    e = tl.exp(z - col_max[None, :])       # [BM, BN]
    col_sum = tl.sum(e, axis=0)            # [BN]
    s = e / col_sum[None, :]
    s = tl.minimum(tl.maximum(s, -1.0), 1.0)  # Hardtanh(-1, 1)

    tl.store(Y + offs_n[:, None] * M + offs_m[None, :], s,
             mask=mask_n[:, None] & mask_m[None, :])


# Stage 3: out[n, c] = sum_m y[n,m] * W2[c,m] + b2[c]   (W2 is [C, M])
@triton.jit
def _linear2(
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

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, M, BK):
        offs_kk = k0 + offs_k
        mask_k = offs_kk < M
        a = tl.load(Y + offs_n[:, None] * M + offs_kk[None, :],
                    mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(W2 + offs_c[None, :] * M + offs_kk[:, None],
                    mask=mask_c[None, :] & mask_k[:, None], other=0.0)
        acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)

    bias = tl.load(B2 + offs_c, mask=mask_c, other=0.0)
    acc += bias[None, :]

    tl.store(OUT + offs_n[:, None] * C + offs_c[None, :], acc,
             mask=mask_n[:, None] & mask_c[None, :])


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

        z = torch.empty((batch, M), dtype=torch.float32, device=x.device)
        y = torch.empty((batch, M), dtype=torch.float32, device=x.device)
        OUT = torch.empty((batch, C), dtype=torch.float32, device=x.device)

        _linear1_relu[(triton.cdiv(batch, 16), triton.cdiv(M, 64))](
            x, W1, B1, z, batch, K, M, BM=16, BN=64, BK=64,
        )
        _softmax_hardtanh[(triton.cdiv(M, 64),)](
            z, y, batch, M, BM=16, BN=64,
        )
        _linear2[(triton.cdiv(batch, 16), triton.cdiv(C, 16))](
            y, W2, B2, OUT, batch, M, C, BM=16, BN=16, BK=64,
        )

        return OUT.to(x.dtype)
