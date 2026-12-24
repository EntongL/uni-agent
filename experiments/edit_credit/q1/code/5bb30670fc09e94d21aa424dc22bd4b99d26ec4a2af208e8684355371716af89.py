import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_clamp_pow_kernel(
    X, W, B, Out,
    M, N, K,
    exponent, min_value,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # Grid: (M // BM, N // BN). Each program computes one BM x BN tile.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    # X: (M, K), W: (N, K), B: (N,)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        a = tl.load(X + offs_m[:, None] * K + offs_k[None, :])
        b = tl.load(W + offs_n[:, None] * K + offs_k[None, :])
        acc += tl.dot(a, tl.trans(b))

    bias = tl.load(B + offs_n).to(tl.float32)
    acc = acc + bias[None, :]

    # clamp_min then pow (x**e = exp(e * log(x)))
    x = tl.maximum(acc, min_value)
    result = tl.exp(exponent * tl.log(x))

    tl.store(Out + offs_m[:, None] * N + offs_n[None, :],
             result.to(Out.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, exponent, min_value):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.exponent = exponent
        self.min_value = min_value

    def forward(self, x):
        x = x.contiguous()
        weight = self.linear.weight  # (N, K)
        bias = self.linear.bias  # (N,)
        M, K = x.shape
        N = weight.shape[0]

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM, BN, BK = 32, 32, 32
        grid = (M // BM, N // BN)
        _linear_clamp_pow_kernel[grid](
            x, weight, bias, out,
            M, N, K,
            self.exponent, self.min_value,
            BM=BM, BN=BN, BK=BK,
            num_warps=4,
        )
        return out
