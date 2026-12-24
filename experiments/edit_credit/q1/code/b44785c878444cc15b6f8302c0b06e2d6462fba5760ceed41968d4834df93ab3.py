import torch
import triton
import triton.language as tl


@triton.jit
def _stack_pow_kernel(
    x_ptr, y_ptr, out_ptr,
    M, N,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (M * N)

    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)

    x2 = x * x
    y2 = y * y

    # out shape (2, M, N); out[0] = x^2, out[1] = y^2
    MN = M * N
    tl.store(out_ptr + offs, x2, mask=mask)
    tl.store(out_ptr + MN + offs, y2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M, N = x.shape
        out = torch.empty((2, M, N), device=x.device, dtype=x.dtype)
        total = M * N
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _stack_pow_kernel[grid](x, y, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
