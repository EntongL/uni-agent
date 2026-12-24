import torch
import triton
import triton.language as tl


@triton.jit
def _stack_pow_kernel(
    x_ptr, y_ptr, out_ptr,
    M, N,
    dim,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M * N

    # out shape: (M, 2, N) when dim==0 else (M, N, 2)
    # out flat index:
    #   dim==0: ((2*row + slot) * N + col)
    #   dim!=0: ((row * N + col) * 2 + slot)
    if dim == 0:
        row = offs // N
        col = offs % N
        xflat = row * N + col
        out0 = (2 * row) * N + col
        out1 = (2 * row + 1) * N + col
    else:
        row = offs // N
        col = offs % N
        xflat = row * N + col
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
        out = torch.empty((M, 2, N) if self.dim == 0 else (M, N, 2),
                          device=x.device, dtype=x.dtype)
        total = M * N
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _stack_pow_kernel[grid](
            x, y, out, M, N, self.dim, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
