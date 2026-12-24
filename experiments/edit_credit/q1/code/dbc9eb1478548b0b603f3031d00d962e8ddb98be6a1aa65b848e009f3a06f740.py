import torch
import triton
import triton.language as tl


@triton.jit
def _clone_sin_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    base = pid * BLOCK_SIZE
    while base < n_elements:
        offsets = base + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(X + offsets, mask=mask)
        y = tl.sin(x)
        tl.store(Y + offsets, y, mask=mask)
        base += num_progs * BLOCK_SIZE


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_elements = x.numel()
        y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 1024
        grid = (256,)
        _clone_sin_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
