import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _k(xg, yg, L, N, M, N0, K: tl.constexpr, M0: tl.constexpr, N1: tl.constexpr):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    pid2 = tl.program_id(2)
    e = tl.arange(0, K)
    b0 = tl.arange(0, M0)
    t0 = tl.arange(0, N1)
    m0 = tl.arange(0, K)
    eB = pid2 + b0
    tB = pid1 + t0
    mB = pid0 + m0
    srcB = (mB * M + eB) * N + tB
    dstB = (mB * M + eB) * N + tB
    mskB = (eB < M0) & (tB < N0) & (mB < K)
    srcB = tl.where(mskB, srcB, 0)
    dstB = tl.where(mskB, dstB, 0)
    x = tl.load(xg + srcB)
    x = tl.reshape(x, (K, M0, N1))
    x = tl.permute(x, (2, 0, 1))
    x = tl.reshape(x, (K, N1, M0))
    x = tl.permute(x, (1, 2, 0))
    x = tl.reshape(x, (N1, M0, K))
    x = tl.permute(x, (2, 1, 0))
    x = tl.reshape(x, (K, M0, N1))
    y = 1.0 / (1.0 + libdevice.exp(-x))
    tl.store(yg + dstB, y, mask=mskB)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        if x.dim() == 4:
            M, B, T, E = x.shape
            N0 = T * E
            M0 = B * E
            N1 = N0
            M0d = M0
            M0 = M0d
            M = M
            K = M
            if N1 <= 0:
                N1 = 1
            if M0d <= 0:
                M0d = 1
            K1 = K
            xg = x.reshape(M, M0d * N1).contiguous()
            y = torch.empty_like(xg)
            L = M0d * N1
            N = L
            if K1 <= 0:
                K1 = 1
            xk = xg.reshape(K1, M0d, N1)
            Lc = M0d * N1
            NK = N
            NK = N
            xk2 = xk.reshape(K1, Lc)
            xk3 = xk2.reshape(K1, M0d, N1)
            xk4 = xk3.reshape(K1, M0d, N1)
            _k[(K1, N1, M0d)](xk4, y.reshape(K1, M0d, N1), Lc, NK, K1, M0d, K=K1, M0=M0d, N1=N1)
            return y.reshape(M, M0d, N1).reshape(M, B, T, E)
        return torch.nn.functional.sigmoid(torch.flip(x, [0]))


if __name__ == "__main__":
    print("flip-sigmoid 4-D Triton candidate; ModelNew defined; OK")
