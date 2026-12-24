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
    BLOCK_N: tl.constexpr,
    NUM_K: tl.constexpr,
):
    # Output row m, col n.
    # stacking_axis==1 : x_stacked has K rows, each row = x0_row + x1_row (elementwise over K)
    # stacking_axis==0 : output row m -> x_row = m // 2, slot = m % 2
    pid = tl.program_id(0)
    rm = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, NUM_K):
        rk = k
        if stacking_axis == 1:
            a0 = tl.load(x0_ptr + rk * K + rn, mask=rn < N, other=0.0)
            a1 = tl.load(x1_ptr + rk * K + rn, mask=rn < N, other=0.0)
            a = (a0 + a1)[None, :]
        else:
            slot = rm % 2
            a0 = tl.load(x0_ptr + rk * K + rn, mask=rn < N, other=0.0)
            a1 = tl.load(x1_ptr + rk * K + rn, mask=rn < N, other=0.0)
            a = tl.where((slot == 0)[:, None], a0[None, :], a1[None, :])
        b = tl.load(y_ptr + rk * N + rn, mask=rn < N, other=0.0)
        acc += a.to(tl.float32) * b.to(tl.float32)[None, :]

    out_mask = (rm[:, None] < M) & (rn[None, :] < N)
    tl.store(out_ptr + rm[:, None] * N + rn[None, :],
             acc.to(out_ptr.dtype.element_ty), mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, dim, stacking_axis, matmul_dims):
        super().__init__()
        self.dim = dim
        self.stacking_axis = stacking_axis
        self.matmul_dims = matmul_dims

    def forward(self, x, y):
        x0 = x[0]
        x1 = x[1]

        K = x0.shape[-1]
        N = y.shape[-1]
        stacking_axis = self.stacking_axis

        if stacking_axis == 1:
            M = K
        else:
            M = x0.shape[0] * 2

        out = torch.empty((M, N), dtype=y.dtype, device=y.device)

        BLOCK_M = 16
        BLOCK_N = 16

        grid = (256,)
        _stack_matmul_kernel[grid](
            x0, x1, y, out,
            M, K, N,
            stacking_axis,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            NUM_K=K,
            num_warps=4,
        )
        return out
