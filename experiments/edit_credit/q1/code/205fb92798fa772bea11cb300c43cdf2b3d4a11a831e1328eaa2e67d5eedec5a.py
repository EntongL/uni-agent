import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _fused_linear_elu_hardshrink(
    A, W, B, C,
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

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    rm = tl.max_contiguous(tl.multiple_of(rm % M, BM), BM)
    rn = tl.max_contiguous(tl.multiple_of(rn % N, BN), BN)

    a_ptrs = A + rm[:, None] * K + rk[None, :]
    w_ptrs = W + rn[None, :] * K + rk[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs)
        w = tl.load(w_ptrs)
        acc = tl.dot(a, w, acc)
        a_ptrs += BK
        w_ptrs += BK * K

    b = tl.load(B + rn)
    acc = acc + b[None, :]

    # ELU
    e = tl.exp(acc)
    acc = tl.where(acc > 0, acc, e - 1)

    # HardShrink (lambda = 0.5)
    acc = tl.where((acc > 0.5) | (acc < -0.5), acc, 0.0)

    c_ptrs = C + rm[:, None] * N + rn[None, :]
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    tl.store(c_ptrs, acc.to(C.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight
        b = self.linear.bias

        M, K = x.shape
        N = w.shape[0]

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = min(64, triton.next_power_of_2(M))
        BN = 64
        BK = 32
        GROUP_M = 8
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _fused_linear_elu_hardshrink[grid](
            x, w, b, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK, GROUP_M=GROUP_M,
            num_warps=4, num_stages=3,
        )
        return out
