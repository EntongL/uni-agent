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
    pid = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_out = tl.program_id(2)

    offs_n0 = tl.arange(0, BLOCK_N0)
    offs_n1 = tl.arange(0, BLOCK_N1)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_out = pid_out * BLOCK_NOUT + tl.arange(0, BLOCK_NOUT)

    # Load tile from each stacked tensor, accumulate along the matmul
    # reduction dim K (dim of size K, which is dim 2 here).
    mask_n0 = offs_n0 < N0
    mask_n1 = offs_n1 < N1
    mask_k = offs_k < K
    mask_out = offs_out < NOUT

    # X0 shape (N0, N1, K)
    x0 = tl.load(X0 + (offs_n0[:, None, None] * N1 * K)
                 + (offs_n1[None, :, None] * K)
                 + offs_k[None, None, :],
                 mask=(mask_n0[:, None, None] & mask_n1[None, :, None]
                       & mask_k[None, None, :]),
                 other=0.0)
    x1 = tl.load(X1 + (offs_n0[:, None, None] * N1 * K)
                 + (offs_n1[None, :, None] * K)
                 + offs_k[None, None, :],
                 mask=(mask_n0[:, None, None] & mask_n1[None, :, None]
                       & mask_k[None, None, :]),
                 other=0.0)

    # Y shape (K, NOUT)
    y = tl.load(Y + offs_k[:, None] * NOUT + offs_out[None, :],
                mask=mask_k[:, None] & mask_out[None, :],
                other=0.0)

    # out[n0, n1, nout] = sum_k (x0[n0,n1,k] + x1[n0,n1,k]) * y[k,nout]
    # = sum_k x0*y + sum_k x1*y
    acc0 = tl.sum(x0 * y[None, None, :], axis=2)
    acc1 = tl.sum(x1 * y[None, None, :], axis=2)
    acc = acc0 + acc1

    # OUT shape (S=2, N0, N1, NOUT)
    out_ptr = OUT + (offs_n0[:, None, None] * N1 * NOUT) \
        + (offs_n1[None, :, None] * NOUT) \
        + offs_out[None, None, :]
    mask_o = mask_n0[:, None, None] & mask_n1[None, :, None] & mask_out[None, None, :]
    tl.store(out_ptr, acc, mask=mask_o)


class ModelNew(nn.Module):
    def __init__(self, dim, stacking_axis, matmul_dims):
        super().__init__()
        self.dim = dim
        self.stacking_axis = stacking_axis
        self.matmul_dims = matmul_dims

    def forward(self, x, y):
        x_stacked = torch.stack(x, dim=self.stacking_axis)
        out = torch.empty(x_stacked.shape[:-1] + (y.shape[-1],),
                          dtype=x_stacked.dtype, device=x_stacked.device)
        S = x_stacked.shape[self.stacking_axis]
        # In reference: x_stacked shape (S, 10, 3), y (5, 8)
        # matmul -> (S, 10, 3, 8)
        N0 = x_stacked.shape[1]
        N1 = x_stacked.shape[2]
        K = x_stacked.shape[3]
        NOUT = y.shape[1]

        BLOCK_N0 = 16
        BLOCK_N1 = 16
        BLOCK_K = 16
        BLOCK_NOUT = 16

        grid = (triton.cdiv(N0, BLOCK_N0),
                triton.cdiv(K, BLOCK_K),
                triton.cdiv(NOUT, BLOCK_NOUT))
        _stack_matmul_kernel[grid](
            x_stacked, x_stacked, y, out,
            N0, N1, K, NOUT,
            BLOCK_N0=BLOCK_N0, BLOCK_N1=BLOCK_N1,
            BLOCK_K=BLOCK_K, BLOCK_NOUT=BLOCK_NOUT,
            num_warps=4,
        )
        return out
