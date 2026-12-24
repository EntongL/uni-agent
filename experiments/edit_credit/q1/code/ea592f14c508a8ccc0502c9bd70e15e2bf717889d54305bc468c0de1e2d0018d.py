import torch
import triton
import triton.language as tl


@triton.jit
def _stack_pow_kernel(
    x_ptr, y_ptr, out_ptr,
    M, N, MN,
    DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < MN

    row = offs // N
    col = offs % N
    xflat = row * N + col

    if DIM == 0:
        # out shape (2, M, N): slot0 flat = xflat, slot1 flat = MN + xflat
        out0 = xflat
        out1 = MN + xflat
    elif DIM == 1:
        # out shape (M, 2, N): slot0 flat = (2*row)*N + col, slot1 = (2*row+1)*N + col
        out0 = (2 * row) * N + col
        out1 = (2 * row + 1) * N + col
    else:
        # out shape (M, N, 2): slot0 flat = (row*N+col)*2, slot1 = (row*N+col)*2 + 1
        out0 = (row * N + col) * 2
        out1 = (row * N + col) * 2 + 1

    xv = tl.load(x_ptr + xflat, mask=mask)
    yv = tl.load(y_ptr + xflat, mask=mask)
    tl.store(out_ptr + out0, xv * xv, mask=mask)
    tl.store(out_ptr + out1, yv * yv, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M, N = x.shape
        MN = M * N
        if self.dim == 0:
            out = torch.empty((2, M, N), device=x.device, dtype=x.dtype)
        elif self.dim == 1:
            out = torch.empty((M, 2, N), device=x.device, dtype=x.dtype)
        else:
            out = torch.empty((M, N, 2), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(MN, BLOCK_SIZE),)
        _stack_pow_kernel[grid](
            x, y, out, M, N, MN, self.dim, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
