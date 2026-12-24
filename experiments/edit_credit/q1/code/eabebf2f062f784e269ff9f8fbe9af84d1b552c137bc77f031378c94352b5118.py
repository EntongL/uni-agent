import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_square_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x = tl.maximum(x, 0.0)
    x = x * x
    tl.store(out_ptr + offsets, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        x_arg = x.contiguous()
        out = out.contiguous()
        n_elements = x_arg.numel()
        BLOCK_SIZE = 1024
        # grid covers all elements with 1D flattened indexing
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _relu_square_kernel[grid](x_arg, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x.shape)


# Keep entry-point compatibility helpers expected by some harnesses.
batch_size = 16
width = 256
height = 256


def get_inputs():
    x = torch.randn(batch_size, height, width)
    return [x]


def get_init_inputs():
    return []
