import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_matmul_kernel(
    x0_ptr, x1_ptr, y_ptr, out_ptr,
    M, K, N,
    stacking_axis,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # output shape: (M, N); M = K if stacking_axis==1 else K*2
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)

        if stacking_axis == 1:
            # row index m corresponds to x row index m (M == K)
            a0 = tl.load(x0_ptr + rm[:, None] * K + rk[None, :],
                         mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
            a1 = tl.load(x1_ptr + rm[:, None] * K + rk[None, :],
                         mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
            a = a0 + a1
        else:
            # stacking_axis == 0: output row m -> x_row = m // 2, slot = m % 2
            x_row = rm // 2
            slot = rm % 2
            a0 = tl.load(x0_ptr + x_row[:, None] * K + rk[None, :],
                         mask=(x_row[:, None] < M) & (rk[None, :] < K), other=0.0)
            a1 = tl.load(x1_ptr + x_row[:, None] * K + rk[None, :],
                         mask=(x_row[:, None] < M) & (rk[None, :] < K), other=0.0)
            a = tl.where((slot == 0)[:, None], a0, a1)

        b = tl.load(y_ptr + rk[:, None] * N + rn[None, :],
                    mask=(rk[:, None] < K) & (rn[None, :] < N), other=0.0)

        acc += tl.dot(a, b)

    out_mask = (rm[:, None] < M) & (rn[None, :] < N)
    tl.store(out_ptr + rm[:, None] * N + rn[None, :], acc.to(out_ptr.dtype.element_ty),
             mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, dim, stacking_axis, matmul_dims):
        super().__init__()
        self.dim = dim
        self.stacking_axis = stacking_axis
        self.matmul_dims = matmul_dims

    def forward(self, x, y):
        x0 = x[0].to(torch.float32)
        x1 = x[1].to(torch.float32)
        y = y.to(torch.float32)

        K = x0.shape[-1]
        N = y.shape[-1]
        stacking_axis = self.stacking_axis

        if stacking_axis == 1:
            M = K
        else:
            M = x0.shape[0] * 2

        out = torch.empty((M, N), dtype=y.dtype, device=y.device)

        BLOCK_M = 16
        BLOCK_K = 16
        BLOCK_N = 16

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _stack_matmul_kernel[grid](
            x0, x1, y, out,
            M, K, N,
            stacking_axis,
            BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        return out
