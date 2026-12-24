import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_matmul_kernel(
    x0, x1, y, out,
    N0, N1, M, K, N,
    stacking_axis,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=out.dtype.element_ty)

    if stacking_axis == 0:
        # stacked shape: (S, N0, N1, K); out (S, N0, N1, N)
        s = offs_m // (N0 * N1)
        n0 = (offs_m % (N0 * N1)) // N1
        n1 = offs_m % N1
        for k in range(0, K, BK):
            kcols = k + offs_k
            x0v = tl.load(x0 + (n0 * N1 + n1) * K + kcols)
            x1v = tl.load(x1 + (n0 * N1 + n1) * K + kcols)
            x = tl.where(s == 0, x0v, x1v)
            yv = tl.load(y + (kcols[:, None]) * N + offs_n[None, :])
            acc += tl.dot(x[None, :], yv)
    else:
        # stacking_axis == 1: stacked shape (N0, S, N1, K); out (N0, S, N1, N)
        n0 = offs_m // (2 * N1)
        s = (offs_m % (2 * N1)) // N1
        n1 = offs_m % N1
        for k in range(0, K, BK):
            kcols = k + offs_k
            x0v = tl.load(x0 + (n0 * N1 + n1) * K + kcols)
            x1v = tl.load(x1 + (n0 * N1 + n1) * K + kcols)
            x = tl.where(s == 0, x0v, x1v)
            yv = tl.load(y + (kcols[:, None]) * N + offs_n[None, :])
            acc += tl.dot(x[None, :], yv)

    out_off = offs_m * N + offs_n
    tl.store(out + out_off, acc)


class ModelNew(nn.Module):
    def __init__(self, dim, stacking_axis, matmul_dims):
        super().__init__()
        self.dim = dim
        self.stacking_axis = stacking_axis
        self.matmul_dims = matmul_dims

    def forward(self, x, y):
        x0 = x[0]
        x1 = x[1]
        S = 2
        N0, N1, K = x0.shape
        N = y.shape[1]
        sa = self.stacking_axis

        if sa == 0:
            total = S * N0 * N1
        else:
            total = N0 * S * N1

        out = torch.empty((total,) + x0.shape[1:] + (N,),
                          device=x0.device, dtype=x0.dtype)

        BM = 32
        BN = 16
        BK = 16
        grid = (triton.cdiv(total, BM), triton.cdiv(N, BN))
        _stack_matmul_kernel[grid](
            x0, x1, y, out,
            N0, N1, S, K, N,
            sa,
            BM=BM, BN=BN, BK=BK,
        )

        if sa == 0:
            return out.view(S, N0, N1, N)
        else:
            return out.view(N0, S, N1, N)
