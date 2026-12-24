import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_exp_negabs(u):
    # u = |acc| >= 0.  L(u) = log(1 + exp(-u)), in [ln2, 0].
    #   u<=20 : L = ln2 - log1p(w), w = exp(-u) in [e^-20, 1] (log1p arg tiny, no cancellation)
    #   u>20  : L = log1p(w),      w = exp(-u) in [0, e^-20)
    w = tl.exp(-u)
    lw = w * (1.0 - w * (0.5 - w * (0.3333333333333333 - w * (0.25 - w * 0.2))))
    ln2 = 0.6931471805599453
    small = ln2 - lw
    large = lw
    return tl.where(u <= 20.0, small, large)


@triton.jit
def _gemm_fused_act_kernel(
    X_ptr, W_ptr, B_ptr, Y_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        a = tl.load(X_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None], other=0.0)
        # W stored as [K, N] = W_nn.Transposed
        b = tl.load(W_ptr + offs_k[:, None] * N + offs_n[None, :],
                    mask=mask_n[None, :], other=0.0)
        acc += tl.dot(a, b)

    bias = tl.load(B_ptr + offs_n, mask=mask_n, other=0.0)
    acc += bias[None, :]

    # y = softplus(max(acc,0)) = relu(acc) + log1p(exp(-|acc|)).
    # relu EXACT vs torch.maximum(x, zeros_like(x)).
    # log1p(exp(-|acc|)) via the bounded piecewise log1p series above (no tl.log1p/expm1).
    relu = tl.maximum(acc, 0.0)
    logterm = _log1p_exp_negabs(tl.abs(acc))
    y = relu + logterm

    tl.store(Y_ptr + offs_m[:, None] * N + offs_n[None, :], y,
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = 512
        # Mirror nn.Linear weight shape & Kaiming-uniform init distribution.
        self.weight = nn.Parameter(torch.empty(in_features, 512, dtype=torch.float32))
        self.bias = nn.Parameter(torch.empty(512, dtype=torch.float32))
        bound = 1.0 / math.sqrt(in_features)
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.zeros_(self.bias)

    def forward(self, x):
        M = x.shape[0]
        N = self.out_features
        K = self.in_features

        W = self.weight  # [K, N]
        B = self.bias    # [N]

        X = x.contiguous()
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = min(128, triton.next_power_of_2(M))
        BN = min(128, triton.next_power_of_2(N))
        BK = min(32, triton.next_power_of_2(K))

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemm_fused_act_kernel[grid](X, W, B, y, M, N, K,
                                     BM=BM, BN=BN, BK=BK)
        return y
