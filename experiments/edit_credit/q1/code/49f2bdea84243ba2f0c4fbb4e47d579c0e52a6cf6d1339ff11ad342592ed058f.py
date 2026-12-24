import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_isneginf_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_idx = block_offset + tl.arange(0, BLOCK_SIZE)
    block_mask = block_idx < n_elements
    x = tl.load(x_ptr + block_idx, mask=block_mask)
    sig = tl.sigmoid(x)
    result = tl.isneginf(sig)
    tl.store(out_ptr + block_idx, result, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sigmoid_isneginf_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
