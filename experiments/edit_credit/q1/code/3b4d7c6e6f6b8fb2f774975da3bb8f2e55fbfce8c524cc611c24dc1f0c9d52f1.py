import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sigmoid_kernel(x_ptr, y_ptr, out_ptr,
                             N, M,
                             BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    mask_n = offs_n < N
    mask_m = offs_m < M
    mask = mask_n[:, None] & mask_m[None, :]

    xv1 = tl.load(x_ptr + offs_m, mask=mask_m, other=0.0)
    yv1 = tl.load(y_ptr + offs_n, mask=mask_n, other=0.0)

    # Full per-element 2D meshgrid tiles (no 2D-broadcast operand into +).
    xv2 = xv1 * tl.full((BLOCK_M,), 1.0, dtype=xv1.dtype)
    yv2 = yv1 * tl.full((BLOCK_N,), 1.0, dtype=yv1.dtype)
    xg = tl.broadcast_to(xv2[None, :], (BLOCK_N, BLOCK_M))
    tg = tl.broadcast_to(yv2[:, None], (BLOCK_N, BLOCK_M))

    combined = xg + tg
    res = tl.sigmoid(combined)

    optr = out_ptr + offs_n[:, None] * M + offs_m[None, :]
    tl.store(optr, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        N = x.shape[0]  # len(x) -> columns (dim 1)
        M = y.shape[0]  # len(y) -> rows (dim 0)
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BLOCK_N = 32
        BLOCK_M = 32
        grid = (triton.cdiv(M, BLOCK_N), triton.cdiv(N, BLOCK_M))
        _meshgrid_sigmoid_kernel[grid](x, y, out, N, M,
                                       BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M)
        return out
