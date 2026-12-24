import torch
import triton
import triton.language as tl


@triton.jit
def _clone_sin_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    y = tl.sin(x)
    tl.store(Y + offsets, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_clone = torch.clone(x)
        y = torch.empty_like(x_clone)
        n_elements = x_clone.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _clone_sin_kernel[grid](x_clone, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
