import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_int(t, exponent: tl.constexpr):
    # integer power via repeated squaring (compile-time unrolled)
    res = tl.full_like(t, 1.0)
    base = t
    e: tl.constexpr = exponent
    if e == 0:
        return res
    if e == 1:
        return t
    # general non-negative integer
    b = t
    r = tl.full_like(t, 1.0)
    i: tl.constexpr = 0
    while i < e:
        if (e >> i) & 1:
            r = r * b
        b = b * b
        i = i + 1
    return r


@triton.jit
def _linear_tanh_pow_kernel(
    Xp, Wp, Bp, Op,
    M, N, K,
    exponent: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        x_ptrs = Xp + offs_m[:, None] * K + offs_k[None, :]
        w_ptrs = Wp + offs_n[None, :] * K + offs_k[:, None]
        x = tl.load(x_ptrs)
        w = tl.load(w_ptrs)
        acc += tl.dot(x, w)

    b = tl.load(Bp + offs_n)
    acc = acc + b[None, :]

    t = tl.math.tanh(acc)
    res = _pow_int(t, exponent)

    o_ptrs = Op + offs_m[:, None] * N + offs_n[None, :]
    tl.store(o_ptrs, res)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, exponent):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.exponent = exponent
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        K = self.in_features
        N = self.out_features
        x2d = x.reshape(-1, K)
        M = x2d.shape[0]

        W = self.linear.weight
        B = self.linear.bias

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = triton.next_power_of_2(max(16, min(64, M)))
        BN = 64
        BK = min(32, triton.next_power_of_2(K))

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_tanh_pow_kernel[grid](
            x2d, W, B, out,
            M, N, K,
            self.exponent,
            BM=BM, BN=BN, BK=BK,
        )

        return out.reshape(*x.shape)
