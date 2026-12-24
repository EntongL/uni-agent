import torch
import triton
import triton.language as tl


@triton.jit
def _log2_rem2_kernel(x_ptr, y_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    lx = tl.log2(x)
    r = tl.fmod(lx, 2.0)
    # PyTorch remainder: result has sign of divisor (positive 2), so non-negative.
    r = tl.where(r < 0, r + 2.0, r)
    tl.store(y_ptr + offs, r, mask=mask)


def _grid(N, BLOCK_SIZE):
    return (triton.cdiv(N, BLOCK_SIZE),)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        _log2_rem2_kernel[_grid(N, BLOCK_SIZE)](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
