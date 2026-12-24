import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_mul_kernel(x_ptr, out_ptr, multiplier, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # softplus(x) = log(1 + exp(x)), numerically stable
    sp = tl.log(1.0 + tl.exp(x))
    y = sp * multiplier
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, multiplier):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        x_2d = x.reshape(-1)
        out_2d = out.reshape(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_mul_kernel[grid](x_2d, out_2d, self.multiplier, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    return [x]


def get_init_inputs():
    return [1.5]
