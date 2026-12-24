import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_exp_kernel(X, Y, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    e = tl.exp(x)
    c = tl.ceil(e)
    tl.store(Y + offs, c, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_orig = x
        total = x.numel()
        y = torch.empty_like(x, memory_format=torch.contiguous_format)
        if total == 0:
            return y
        xb = x.contiguous()
        yb = y.view(-1)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _ceil_exp_kernel[grid](xb, yb, total, BLOCK_SIZE=BLOCK_SIZE)
        return y


def get_inputs():
    x = torch.randn(1, 10)
    return [x]


def get_init_inputs():
    return []
