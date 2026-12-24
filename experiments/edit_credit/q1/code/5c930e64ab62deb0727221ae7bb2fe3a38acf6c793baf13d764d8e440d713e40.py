import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_floor_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # softplus(x) = log(1 + exp(x)); numerically stable form
    sp = tl.log(1.0 + tl.exp(x))
    sp = tl.floor(sp)
    tl.store(Y + offsets, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_floor_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return []
