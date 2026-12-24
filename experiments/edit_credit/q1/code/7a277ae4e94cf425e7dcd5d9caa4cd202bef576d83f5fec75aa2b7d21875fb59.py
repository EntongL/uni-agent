import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_elu_hardshrink_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BM)
    grid_n = tl.cdiv(N, BN)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = tl.minimum(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = x_ptr + (offs_m[:, None] * K + offs_k[None, :])
    # W is [N, K]; need W[n, k]
    w_ptrs = w_ptr + (offs_n[None, :] * K + offs_k[:, None])

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc += tl.dot(a, b)
        x_ptrs += BK
        w_ptrs += BK * K

    bias = tl.load(b_ptr + offs_n)
    acc += bias[None, :]

    # elu(x, alpha=1.0): x if x > 0 else expm1(x)
    elu = tl.where(acc > 0, acc, tl.exp(acc) - 1.0)
    # hardshrink(x, lambda=0.5): x if x < -0.5 or x > 0.5 else 0
    hs = tl.where((elu < -0.5) | (elu > 0.5), elu, 0.0)

    out_ptrs = out_ptr + (offs_m[:, None] * N + offs_n[None, :])
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(out_ptrs, hs.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        w = self.linear.weight
        bias = self.linear.bias
        if bias is None:
            bias = torch.zeros(w.shape[0], device=x.device, dtype=x.dtype)
        M, K = x.shape
        N = w.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = min(64, triton.next_power_of_2(M))
        BN = 64
        BK = 32
        GROUP_M = 8
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _linear_elu_hardshrink_kernel[grid](
            x, w, bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK, GROUP_M=GROUP_M,
        )
        return out
