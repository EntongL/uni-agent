import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_ceil_kernel(x_ptr, y_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    neg = -x
    # ceil(-x) = -floor(x) for finite x
    out = -tl.floor(x)
    tl.store(y_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _neg_ceil_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y


def get_inputs():
    x = torch.tensor([0.5, -1.5, 2.3], dtype=torch.float)
    return [x]


def get_init_inputs():
    return []
