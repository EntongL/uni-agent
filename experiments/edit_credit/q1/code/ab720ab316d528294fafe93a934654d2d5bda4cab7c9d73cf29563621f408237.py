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

    xb = tl.load(X + ridx, mask=rmask, other=1.0)
    # torch.triu keeps the upper triangle: element (i,j) kept iff i <= j.
    # Reference computes acos over the whole input then zero-strictly-lower-triangle.
    # Inputs are torch.rand in [0,1); clamp to [-1,1] domain for acos safety.
    xb = tl.where(xb > 1.0, 1.0, xb)
    xb = tl.where(xb < -1.0, -1.0, xb)
    acosv = tl.acos(xb)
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
