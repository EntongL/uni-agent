import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_flat_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    isinf = tl.abs(x) == float("inf")
    tl.store(out_ptr + offsets, isinf, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1)
        n_elements = flat.numel()
        out = torch.empty(n_elements, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isinf_flat_kernel[grid](flat, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
