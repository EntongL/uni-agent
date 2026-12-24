import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _gelu_approx(z):
    # GELU tanh approximation
    c = 0.7978845608028654  # 0.7 * sqrt(2/pi)
    t = tl.math.tanh(c * (z + 0.044715 * z * z * z))
    return 0.5 * z * (1.0 + t)


@triton.jit
def _linear_gelu_relu_kernel(
    X, W, B, Y,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    # X : [M, K]  (row-major), W : [N, K] (row-major), B : [N], Y : [M, N]
    pid = tl.program_id(0)

    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n

    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    rm = tl.max_contiguous(tl.multiple_of(rm % M, BM), BM)
    rn = tl.max_contiguous(tl.multiple_of(rn % N, BN), BN)

    x_ptrs = X + rm[:, None] * K + rk[None, :]
    w_ptrs = W + rn[:, None] * K + rk[None, :]

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for k in range(0, tl.cdiv(K, BK)):
        xk = tl.load(x_ptrs)
        wk = tl.load(w_ptrs)
        acc = tl.dot(xk, tl.trans(wk), acc)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B + rn)
    acc = acc + bias[None, :]

    # GELU then ReLU
    z = acc
    z = _gelu_approx(z)
    z = tl.maximum(z, 0.0)

    y_ptrs = Y + rm[:, None] * N + rn[None, :]
    mask_m = rm[:, None] < M
    mask_n = rn[None, :] < N
    tl.store(y_ptrs, z, mask=mask_m & mask_n)


def _next_pow2(v):
    n = 1
    while n < v:
        n <<= 1
    return n


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        # Mirror reference Linear params (same init) so shapes/dtype match.
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        weight = self.linear.weight
        bias = self.linear.bias
        M, K = x.shape
        N = self.out_features

        y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = _next_pow2(max(16, min(128, M)))
        BN = _next_pow2(max(16, min(128, N)))
        BK = 32

        # ensure dot-friendly dims
        while BM < 16:
            BM *= 2
        while BN < 16:
            BN *= 2

        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _linear_gelu_relu_kernel[grid](
            x, weight, bias, y,
            M, N, K,
            BM=BM, BN=BN, BK=BK, GROUP_M=8,
        )
        return y
