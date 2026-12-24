import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(X, Y, M, N, BLOCK_SIZE: tl.constexpr):
    col = tl.program_id(0)
    row0 = tl.program_id(1)
    offs = col + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    acc = tl.zeros([BLOCK_SIZE], dtype=X.dtype.element_ty)
    for r in range(row0, M):
        ptr = X + r * N + offs
        x = tl.load(ptr, mask=mask)
        lx = tl.log(x)
        acc += lx
        tl.store(Y + r * N + offs, acc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        grid = (N, M)
        _log_cumsum_kernel[grid](x, y, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
