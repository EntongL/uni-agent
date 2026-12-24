import torch
import triton
import triton.language as tl


@triton.jit
def _clamp_leaky_relu_kernel(x_ptr, out_ptr, n_elements,
                             BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_index = block_offset + tl.arange(0, BLOCK_SIZE)
    block_mask = block_index < n_elements
    x = tl.load(x_ptr + block_index, mask=block_mask)
    x = tl.clamp(x, 0.0, 1.0)
    x = tl.where(x > 0, x, 0.01 * x)  # leaky_relu with default negative_slope=0.01
    tl.store(out_ptr + block_index, x, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _clamp_leaky_relu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
