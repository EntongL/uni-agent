import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_gelu_kernel(Xp, Wp, Bp, Op,
                             M, N, K,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                             GROUP_M: tl.constexpr):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = Xp + (offs_m[:, None] * K + offs_k[None, :])
    # W stored [N, K] row-major; load [K, N] tile via strides (1, K)
    w_ptrs = Wp + (offs_k[:, None] + offs_n[None, :] * K)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        x = tl.load(x_ptrs)
        w = tl.load(w_ptrs)
        acc = tl.dot(x, w, acc)
        x_ptrs += BK
        w_ptrs += BK * N

    b = tl.load(Bp + offs_n)
    acc = acc + b[None, :]

    # fused activation: gelu(tanh(x))
    t = tl.math.tanh(acc)
    h = 0.5 * acc * (1.0 + t)

    out_ptrs = Op + (offs_m[:, None] * N + offs_n[None, :])
    tl.store(out_ptrs, h)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        out = torch.empty_like(x)
        w = self.linear.weight
        b = self.linear.bias
        M, K = x.shape
        N = w.shape[0]
        grid = (triton.cdiv(M, 16) * triton.cdiv(N, 16),)
        _linear_tanh_gelu_kernel[grid](
            x, w, b, out, M, N, K,
            BM=16, BN=16, BK=32, GROUP_M=8,
        )
        return out
