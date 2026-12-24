import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_isneginf_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_index = block_offset + tl.arange(0, BLOCK_SIZE)
    mask = block_index < n_elements
    x = tl.load(x_ptr + block_index, mask=mask)
    x_relu6 = tl.maximum(tl.minimum(x, 6.0), 0.0)
    result = tl.isneginf(x_relu6)
    tl.store(out_ptr + block_index, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _relu6_isneginf_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
