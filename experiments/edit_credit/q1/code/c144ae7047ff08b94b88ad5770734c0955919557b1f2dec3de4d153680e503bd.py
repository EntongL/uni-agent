import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_max_fuse_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # tanh(x) = (exp(2x)-1)/(exp(2x)+1) in stable form: sign * (1 - 2/(exp(2|x|)+1))
    # use exp-based stable tanh
    ax = tl.abs(x)
    e = tl.exp(2.0 * ax)
    tanh_pos = (e - 1.0) / (e + 1.0)
    tx = tl.where(x >= 0, tanh_pos, -tanh_pos)
    res = tl.maximum(tx, 0.5)
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_max_fuse_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
