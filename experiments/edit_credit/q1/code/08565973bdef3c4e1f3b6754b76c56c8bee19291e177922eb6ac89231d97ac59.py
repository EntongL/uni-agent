import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm1_kernel(
    X, Y, XY,
    M, K1, K2,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # XY = X @ Y, X: (M, K1), Y: (K1, K2), XY: (M, K2)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K1 + offs_k[None, :]
    y_ptrs = Y + offs_k[:, None] * K2 + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in range(0, K1, BK):
        a = tl.load(x_ptrs)
        b = tl.load(y_ptrs)
        acc += tl.dot(a, b)
        x_ptrs += BK
        y_ptrs += BK * K2

    xy_ptrs = XY + offs_m[:, None] * K2 + offs_n[None, :]
    tl.store(xy_ptrs, acc)


@triton.jit
def _linear_glu_kernel(
    XY, W, B, OUT,
    M, K2, N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # OUT[m, n] = (XY @ W[n,:] + B[n]) * sigmoid(XY @ W[n+N/2,:] + B[n+N/2])
    # XY: (M, K2), W: (N, K2), B: (N,), OUT: (M, N//2)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    N_half = N // 2

    x_ptrs = XY + offs_m[:, None] * K2 + offs_k[None, :]
    w1_ptrs = W + offs_n[:, None] * K2 + offs_k[None, :]
    w2_ptrs = W + (offs_n[:, None] + N_half) * K2 + offs_k[None, :]

    acc1 = tl.zeros((BM, BN), dtype=XY.dtype.element_ty)
    acc2 = tl.zeros((BM, BN), dtype=XY.dtype.element_ty)

    for _ in range(0, K2, BK):
        a = tl.load(x_ptrs)
        w1 = tl.load(w1_ptrs)
        w2 = tl.load(w2_ptrs)
        acc1 += tl.dot(a, tl.trans(w1))
        acc2 += tl.dot(a, tl.trans(w2))
        x_ptrs += BK
        w1_ptrs += BK
        w2_ptrs += BK

    b1 = tl.load(B + offs_n)
    b2 = tl.load(B + offs_n + N_half)
    acc1 += b1[None, :]
    acc2 += b2[None, :]

    out = acc1 * tl.sigmoid(acc2)

    out_ptrs = OUT + offs_m[:, None] * N_half + offs_n[None, :]
    tl.store(out_ptrs, out)


class ModelNew(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.linear = nn.Linear(input_size, hidden_size * 2)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        M, K1 = x.shape
        K2 = y.shape[1]
        N = self.linear.weight.shape[0]
        N_half = N // 2

        W = self.linear.weight
        B = self.linear.bias

        xy = torch.empty((M, K2), device=x.device, dtype=x.dtype)
        out = torch.empty((M, N_half), device=x.device, dtype=x.dtype)

        BM1, BN1, BK1 = 16, 16, 16
        grid1 = (triton.cdiv(M, BM1), triton.cdiv(K2, BN1))
        _gemm1_kernel[grid1](x, y, xy, M, K1, K2, BM=BM1, BN=BN1, BK=BK1)

        BM2, BN2, BK2 = 16, 16, 16
        grid2 = (triton.cdiv(M, BM2), triton.cdiv(N_half, BN2))
        _linear_glu_kernel[grid2](xy, W, B, out, M, K2, N, BM=BM2, BN=BN2, BK=BK2)

        return out
