import torch
import triton
import triton.language as tl


@triton.jit
def _clamp_leaky_relu_kernel(x_ptr, out_ptr, n_elements, block_size: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * block_size
    block_index = block_offset + tl.arange(0, block_size)
    block_mask = block_index < n_elements
    x = tl.load(x_ptr + block_index, mask=block_mask)
    x = tl.clamp(x, 0.0, 1.0)
    x = tl.where(x > 0, x, x * 0.01)
    tl.store(out_ptr + block_index, x, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        block_size = 1024
        grid = (triton.cdiv(n_elements, block_size),)
        _clamp_leaky_relu_kernel[grid](x, out, n_elements, block_size=block_size)
        return out
