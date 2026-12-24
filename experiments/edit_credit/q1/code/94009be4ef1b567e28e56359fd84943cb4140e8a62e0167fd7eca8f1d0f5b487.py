import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_elu_hardshrink_kernel(
    Xp, Wp, Bp, Op,
    M, K, N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = Xp + offs_m[:, None] * K + offs_k[None, :]
    # W is stored [N, K]; row n, col k -> offset n*K + k
    w_ptrs = Wp + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=Xp.dtype.element_ty)
    m_mask = offs_m[:, None] < M
    n_mask = offs_n[None, :] < N
    k_mask = offs_k < K

    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs, mask=m_mask & (offs_k[None, :] < K), other=0.0)
        b = tl.load(w_ptrs, mask=(offs_n[None, :] < N) & (offs_k[:, None] < K), other=0.0)
        acc += tl.dot(a, b)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(Bp + offs_n, mask=offs_n < N, other=0.0)
    acc += bias[None, :]

    # ELU(x) = x (x>=0) else alpha*(exp(x)-1), alpha=1.0
    e = tl.exp(acc)
    acc = tl.where(acc >= 0, acc, e - 1.0)

    # hardshrink(x, lambda=0.5) = x if |x|>0.5 else 0
    acc = tl.where((acc > 0.5) | (acc < -0.5), acc, 0.0)

    o_ptrs = Op + offs_m[:, None] * N + offs_n[None, :]
    tl.store(o_ptrs, acc, mask=m_mask & n_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        weight = self.linear.weight   # [N, K]
        bias = self.linear.bias       # [N]
        x2d = x.reshape(-1, x.shape[-1])
        M = x2d.shape[0]
        K = x2d.shape[1]
        N = weight.shape[0]
        x2d = x2d.contiguous()

        out = torch.empty((M, N), device=x2d.device, dtype=x2d.dtype)

        BM = min(64, max(16, triton.next_power_of_2(M)))
        BN = 64
        BK = 64

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_elu_hardshrink_kernel[grid](
            x2d, weight, bias, out, M, K, N,
            BM=BM, BN=BN, BK=BK,
        )

        return out.reshape(*x.shape[:-1], N)
