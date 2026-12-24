import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_matmul_kernel(
    X0, X1, Y, OUT,
    N0, N1, K, NOUT,
    BLOCK_N0: tl.constexpr,
    BLOCK_N1: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_NOUT: tl.constexpr,
):
    # Grid: (N0 tiles, K tiles, NOUT tiles)
    # OUT layout: (S=2, N0, N1, NOUT); each program writes both s=0 and s=1.
    pid_n0 = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_out = tl.program_id(2)

    offs_n0 = pid_n0 * BLOCK_N0 + tl.arange(0, BLOCK_N0)
    offs_n1 = tl.arange(0, BLOCK_N1)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_out = pid_out * BLOCK_NOUT + tl.arange(0, BLOCK_NOUT)

    mask_n0 = offs_n0 < N0
    mask_n1 = offs_n1 < N1
    mask_k = offs_k < K
    mask_out = offs_out < NOUT

    # X0/X1 shape (N0, N1, K)
    x0 = tl.load(X0 + (offs_n0[:, None] * N1 + offs_n1[None, :]) * K
                 + offs_k[None, None, :],
                 mask=(mask_n0[:, None, None] & mask_n1[None, :, None]
                       & mask_k[None, None, :]),
                 other=0.0)
    x1 = tl.load(X1 + (offs_n0[:, None] * N1 + offs_n1[None, :]) * K
                 + offs_k[None, None, :],
                 mask=(mask_n0[:, None, None] & mask_n1[None, :, None]
                       & mask_k[None, None, :]),
                 other=0.0)

    # Y shape (K, NOUT)
    y = tl.load(Y + offs_k[:, None] * NOUT + offs_out[None, :],
                mask=mask_k[:, None] & mask_out[None, :],
                other=0.0)

    # acc[n0, n1, nout] = sum_k (x0[n0,n1,k] + x1[n0,n1,k]) * y[k,nout]
    xsum = x0 + x1
    acc = tl.sum(xsum * y[None, None, :], axis=2)

    mask_o = mask_n0[:, None, None] & mask_n1[None, :, None] & mask_out[None, None, :]
    out_base = OUT + (offs_n0[:, None, None] * N1 + offs_n1[None, :, None]) * NOUT \
        + offs_out[None, None, :]
    # s=0 plane
    tl.store(out_base, acc, mask=mask_o)
    # s=1 plane: OUT + S*N0*N1*NOUT
    tl.store(out_base + N0 * N1 * NOUT, acc, mask=mask_o)


class ModelNew(nn.Module):
    def __init__(self, dim, stacking_axis, matmul_dims):
        super().__init__()
        self.dim = dim
        self.stacking_axis = stacking_axis
        self.matmul_dims = matmul_dims

    def forward(self, x, y):
        x0 = x[0]
        x1 = x[1]
        S = len(x)
        N0 = x0.shape[0]
        N1 = x0.shape[1]
        K = x0.shape[2]
        NOUT = y.shape[1]

        out = torch.empty((S, N0, N1, NOUT),
                          dtype=x0.dtype, device=x0.device)

        BLOCK_N0 = 16
        BLOCK_N1 = 16
        BLOCK_K = 16
        BLOCK_NOUT = 16

        grid = (triton.cdiv(N0, BLOCK_N0),
                triton.cdiv(K, BLOCK_K),
                triton.cdiv(NOUT, BLOCK_NOUT))
        _stack_matmul_kernel[grid](
            x0, x1, y, out,
            N0, N1, K, NOUT,
            BLOCK_N0=BLOCK_N0, BLOCK_N1=BLOCK_N1,
            BLOCK_K=BLOCK_K, BLOCK_NOUT=BLOCK_NOUT,
            num_warps=4,
        )
        return out
