import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_triu_kernel(X, Out, M, N, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m = offs_m[:, None]
    n = offs_n[None, :]
    ridx = m * N + n
    m_ok = offs_m[:, None] < M
    n_ok = offs_n[None, :] < N
    rmask = m_ok & n_ok

    xb = tl.load(X + ridx, mask=rmask, other=0.0)
    # Domain clamp for acos (inputs are torch.rand in [0,1)); keep within [-1,1].
    xb = tl.where(xb > 1.0, 1.0, xb)
    xb = tl.where(xb < -1.0, -1.0, xb)

    # Stable acos on the whole [-1,1] via the half-angle identity, split by sign so
    # no branch divides by a near-zero denominator:
    #   x >= 0: acos(x) = 2 * atan( sqrt((1-x)/(1+x)) )      ratio in [0,1], denom >= 1
    #   x <  0: acos(x) = pi - 2 * atan( sqrt((1+x)/(1-x)) ) ratio in [0,1], denom >= 1
    one = 1.0
    num_p = tl.sqrt(tl.maximum(one - xb, 0.0) / (one + xb))   # valid x>=0 branch
    num_n = tl.sqrt(tl.maximum(one + xb, 0.0) / (one - xb))   # valid x<0  branch
    pos = 2.0 * tl.atan(num_p)
    neg = 3.14159265358979323846264338327950288419716939937510582097494 - 2.0 * tl.atan(num_n)
    acosv = tl.where(xb >= 0.0, pos, neg)

    keep = (m <= n) & rmask
    out = tl.where(keep, acosv, 0.0)
    tl.store(Out + ridx, out, mask=rmask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        M = x.shape[1]
        N = x.shape[2]
        out = torch.empty_like(x)
        BM = 16
        BN = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        for b in range(B):
            _acos_triu_kernel[grid](
                x[b], out[b], M, N, BM=BM, BN=BN,
            )
        return out
