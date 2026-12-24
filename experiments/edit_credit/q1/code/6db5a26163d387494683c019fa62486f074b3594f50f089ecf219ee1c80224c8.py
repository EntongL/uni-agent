import torch
import triton
import triton.language as tl


@triton.jit
def _clip_sqrt_kernel(X, Y, N_ELEMENTS, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0) * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N_ELEMENTS
    x = tl.load(X + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, 0.0), 1.0)
    y = tl.sqrt(x)
    tl.store(Y + offs, y, mask=mask)


def _grid_meta(N_ELEMENTS, BLOCK_SIZE):
    return (triton.cdiv(N_ELEMENTS, BLOCK_SIZE),)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N_ELEMENTS = x.numel()
        BLOCK_SIZE = 1024
        if BLOCK_SIZE > N_ELEMENTS:
            BLOCK_SIZE = max(16, triton.next_power_of_2(N_ELEMENTS))
        Y = torch.empty_like(x)
        _clip_sqrt_kernel[_grid_meta(N_ELEMENTS, BLOCK_SIZE)](x, Y, N_ELEMENTS, BLOCK_SIZE=BLOCK_SIZE)
        return Y
